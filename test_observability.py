import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests
import brain
from database import DatabaseManager


def event(content=None, finish=None, **delta):
    if content is not None:
        delta["content"] = content
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


class LLMObservabilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = DatabaseManager(str(Path(self.temp.name) / "test.db"))
        self.agent = brain.BrainAgent()
        self.patcher = patch.object(brain, "db", self.db)
        self.patcher.start()
        self.clock = 100.0

    def tearDown(self):
        self.patcher.stop()
        self.agent._memory_executor.shutdown(wait=True)
        self.temp.cleanup()

    def response(self, events=(), body=None):
        response = Mock()
        response.status_code = 200
        response.headers = {"Content-Type": "text/event-stream" if body is None else "application/json"}
        response.json.return_value = body

        def lines(**kwargs):
            for item in events:
                self.clock += 0.25
                if isinstance(item, Exception):
                    raise item
                yield "data: " + (item if isinstance(item, str) else json.dumps(item, ensure_ascii=False))
                yield ""
        response.iter_lines.side_effect = lines
        return response

    def invoke(self, response, **kwargs):
        with patch.object(brain.requests, "post", return_value=response) as post, \
             patch.object(brain.time, "monotonic", side_effect=lambda: self.clock), \
             self.assertLogs("Brain", level="INFO") as logs:
            result = self.agent._call_llm([
                {"role": "system", "content": "SECRET_SYSTEM"},
                {"role": "user", "content": "SECRET_USER"}], retries=0, **kwargs)
        metrics = [json.loads(line.split("LLM metrics ", 1)[1]) for line in logs.output
                   if "LLM metrics " in line]
        self.assertEqual(len(metrics), 1)
        self.assertNotIn("SECRET_SYSTEM", "\n".join(logs.output))
        self.assertNotIn("SECRET_USER", "\n".join(logs.output))
        response.close.assert_called_once()
        return result, metrics[0], post

    def test_stream_measures_first_visible_text_not_role_or_reasoning(self):
        response = self.response([event(role="assistant"), event(reasoning_content="PRIVATE_REASONING"),
                                  event("你好"), event("呀"), event(finish="stop"), "[DONE]"])
        result, metrics, post = self.invoke(response, stream=True)
        self.assertEqual(result, "你好呀")
        self.assertEqual(metrics["ttft_ms"], 750)
        self.assertEqual(metrics["elapsed_ms"], 1500)
        self.assertEqual(metrics["outcome"], "ok")
        self.assertEqual(metrics["prompt_chars"], len("SECRET_SYSTEMSECRET_USER"))
        self.assertTrue(post.call_args.kwargs["json"]["stream"])

    def test_nonstream_reports_no_ttft_and_server_usage(self):
        response = self.response(body={"choices": [{"finish_reason": "stop", "message": {"content": "你好"}}],
                                       "usage": {"prompt_tokens": 13, "completion_tokens": 2}})
        result, metrics, post = self.invoke(response)
        self.assertEqual(result, "你好")
        self.assertIsNone(metrics["ttft_ms"])
        self.assertEqual(metrics["prompt_tokens"], 13)
        self.assertNotIn("stream", post.call_args.kwargs["json"])

    def test_opt_in_config_and_json_fallback(self):
        self.db.set_config("llm_stream_metrics", True)
        response = self.response(body={"choices": [{"finish_reason": "stop", "message": {"content": "好"}}]})
        result, metrics, post = self.invoke(response)
        self.assertEqual(result, "好")
        self.assertEqual(metrics["stream_fallback"], "json")
        self.assertIsNone(metrics["ttft_ms"])
        self.assertTrue(post.call_args.kwargs["json"]["stream"])

    def test_truncated_stream_is_never_returned(self):
        result, metrics, _ = self.invoke(self.response([event("半句话"), event(finish="length"), "[DONE]"]), stream=True)
        self.assertEqual(result, "")
        self.assertEqual(metrics["outcome"], "truncated")

    def test_broken_stream_is_never_returned(self):
        for ending in ([], ["[DONE]"], [requests.ConnectionError("broken")]):
            with self.subTest(ending=ending):
                result, metrics, _ = self.invoke(self.response([event("半句话")] + ending), stream=True)
                self.assertEqual(result, "")
                self.assertEqual(metrics["outcome"], "invalid_response")

    def test_reasoning_only_response_is_empty(self):
        result, metrics, _ = self.invoke(self.response([
            event(reasoning_content="不能发出去"), event(finish="stop"), "[DONE]"]), stream=True)
        self.assertEqual(result, "")
        self.assertIsNone(metrics["ttft_ms"])
        self.assertEqual(metrics["outcome"], "empty")

    def test_stream_usage_event_does_not_replace_text(self):
        result, metrics, _ = self.invoke(self.response([event("好"), event(finish="stop"),
            {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 1}}, "[DONE]"]), stream=True)
        self.assertEqual(result, "好")
        self.assertEqual(metrics["completion_tokens"], 1)

    def test_stream_deadline_rejects_late_completion(self):
        self.agent.LLM_TOTAL_TIMEOUT = 1
        response = self.response([event("还"), event("没"), event("完"), event(finish="stop"), "[DONE]"])
        result, metrics, _ = self.invoke(response, stream=True)
        self.assertEqual(result, "")
        self.assertEqual(metrics["outcome"], "timeout")

    def test_http_error_is_measured_and_response_closed(self):
        response = self.response()
        response.status_code = 429
        response.raise_for_status.side_effect = requests.HTTPError("rate limited")
        result, metrics, _ = self.invoke(response, stream=True)
        self.assertEqual(result, "")
        self.assertEqual(metrics["status"], 429)
        self.assertEqual(metrics["outcome"], "http_error")

    def test_retry_records_attempt_and_total_time_separately(self):
        response = self.response(body={"choices": [{"finish_reason": "stop", "message": {"content": "好"}}]})
        calls = 0
        def request(*args, **kwargs):
            nonlocal calls
            calls += 1
            self.clock += 2
            if calls == 1:
                raise requests.Timeout("no header")
            return response
        def sleep(seconds):
            self.clock += seconds
        with patch.object(brain.requests, "post", side_effect=request), \
             patch.object(brain.time, "monotonic", side_effect=lambda: self.clock), \
             patch.object(brain.time, "sleep", side_effect=sleep), \
             self.assertLogs("Brain", level="INFO") as logs:
            self.assertEqual(self.agent._call_llm([], retries=1), "好")
        metrics = [json.loads(line.split("LLM metrics ", 1)[1]) for line in logs.output if "LLM metrics " in line]
        self.assertEqual([m["outcome"] for m in metrics], ["timeout", "ok"])
        self.assertEqual(metrics[1]["elapsed_ms"], 2000)
        self.assertEqual(metrics[1]["call_elapsed_ms"], 4500)


if __name__ == "__main__":
    unittest.main()
