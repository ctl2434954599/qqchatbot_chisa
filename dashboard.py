DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>QQ 机器人 · 控制台</title>
<style>
  :root { --bg:#0f172a; --panel:#1e293b; --border:#334155; --text:#f8fafc; --accent:#38bdf8; }
  body { font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg);
         color:var(--text); margin:0; padding:24px; }
  .container { max-width:1180px; margin:0 auto; display:grid; grid-template-columns:1fr 1fr; gap:18px; }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:18px; }
  .card.full { grid-column: span 2; }
  h2 { margin:0 0 10px; color:var(--accent); font-size:1.1rem; }
  h3 { margin:14px 0 6px; font-size:.95rem; color:#cbd5e1; }
  label { display:block; margin-top:8px; font-size:.85rem; color:#cbd5e1; }
  input, textarea, select { width:100%; background:#0f172a; border:1px solid var(--border); color:#fff;
         padding:8px; border-radius:6px; margin-top:4px; box-sizing:border-box; }
  button { background:var(--accent); color:#0f172a; border:none; padding:8px 14px; font-weight:600;
         border-radius:6px; cursor:pointer; margin-top:10px; }
  button.ghost { background:#334155; color:#e2e8f0; }
  .muted { color:#94a3b8; font-size:.85rem; }
  .stat { display:inline-block; margin-right:16px; font-size:.9rem; }
  .stat b { color:var(--accent); font-size:1.05rem; }
  table { width:100%; border-collapse:collapse; font-size:.82rem; margin-top:8px; }
  th, td { text-align:left; border-bottom:1px solid var(--border); padding:5px 4px; }
  td.wrap { max-width:420px; word-break:break-all; }
  .row { display:flex; gap:10px; }
  .row > div { flex:1; }
</style>
</head>
<body>
<div class="container">
  <div class="card full">
    <h2>🚀 QQ 机器人控制台</h2>
    <div id="stats" class="muted">统计加载中…</div>
  </div>

  <div class="card">
    <h2>🔑 模型 API</h2>
    <div id="apiHint" class="muted"></div>
    <label>Base URL</label><input id="base_url">
    <label>API Key（留空则不修改）</label><input id="api_key" type="password" placeholder="sk-...">
    <label>模型</label><input id="model">
    <button onclick="saveApi()">保存</button>
  </div>

  <div class="card">
    <h2>👑 权限与群聊策略</h2>
    <label>主人 QQ（最高权限）</label><input id="owner_qq">
    <label>群聊随机回复概率（0~1，默认 0.05）</label><input id="prob" type="number" step="0.01" min="0" max="1">
    <label><input type="checkbox" id="qreply" style="width:auto"> 群内提问直接回复</label>
    <label>群聊上下文条数</label><input id="ctx_limit" type="number" min="0" max="60">
    <label><input type="checkbox" id="growth_on" style="width:auto"> 开启自动成长</label>
    <label>成长反思间隔（每 N 轮）</label><input id="growth_interval" type="number" min="0">
    <label>全局指令（作用于所有会话）</label><textarea id="owner_directives" rows="3"></textarea>
    <button onclick="saveGeneral()">保存策略</button>
  </div>

  <div class="card">
    <h2>🎭 独立人设库</h2>
    <table id="personaTable"><thead><tr><th>ID</th><th>名字</th><th>语气</th></tr></thead><tbody></tbody></table>
    <h3>新建 / 覆盖</h3>
    <label>ID（留空=新建）</label><input id="p_id">
    <label>名字</label><input id="p_name">
    <label>身份设定</label><textarea id="p_identity" rows="2"></textarea>
    <label>表达风格</label><textarea id="p_tone" rows="2"></textarea>
    <label>背景资料</label><textarea id="p_background" rows="2"></textarea>
    <label>素材文件名（data/ 下，可空）</label><input id="p_memory_file">
    <button onclick="savePersona()">保存人设</button>
    <h3>绑定到聊天对象 / 群</h3>
    <label>作用域（如 123456 或 qq:group:群号）</label><input id="bind_user">
    <label>人设 ID（留空=恢复全局）</label><input id="bind_persona">
    <button class="ghost" onclick="bindPersona()">绑定</button>
  </div>

  <div class="card">
    <h2>🌱 成长笔记</h2>
    <div id="growthList" class="muted">加载中…</div>
    <label>手动追加一条</label><input id="growth_text">
    <button onclick="addGrowth()">追加</button>
  </div>

  <div class="card">
    <h2>🏷️ 全局人设</h2>
    <label>Bot 名字</label><input id="g_name">
    <label>基础身份</label><textarea id="g_identity" rows="3"></textarea>
    <label>核心语气</label><textarea id="g_tone" rows="2"></textarea>
    <label>角色背景（evolved_notes）</label><textarea id="g_notes" rows="4"></textarea>
    <button onclick="saveGlobal()">保存</button>
  </div>

  <div class="card">
    <h2>💬 主动发消息</h2>
    <label>目标类型</label>
    <select id="msg_type"><option value="private">私聊好友</option><option value="group">QQ 群</option></select>
    <label>目标 QQ / 群号</label><input id="target_id">
    <label>内容</label><textarea id="send_text" rows="3"></textarea>
    <button onclick="sendQQ()">发送</button>
  </div>
</div>

<script>
async function j(url, opt) { const r = await fetch(url, opt); return r.json(); }
function val(id) { return document.getElementById(id).value.trim(); }

async function loadStats() {
  const s = await j('/api/stats');
  document.getElementById('stats').innerHTML =
    `<span class="stat">记忆 <b>${s.memories}</b></span>
     <span class="stat">作用域 <b>${s.profiles}</b></span>
     <span class="stat">人设 <b>${s.personas}</b></span>
     <span class="stat">成长笔记 <b>${s.growth}</b></span>
     <span class="stat">群消息缓存 <b>${s.group_messages}</b></span>
     <span class="stat">群 <b>${s.groups}</b></span>`;
}

async function loadApi() {
  const c = await j('/api/config');
  document.getElementById('base_url').value = c.base_url || '';
  document.getElementById('model').value = c.model || '';
  document.getElementById('apiHint').textContent = '当前密钥：' + (c.api_key_masked || '（未配置）');
}

async function loadGeneral() {
  const g = await j('/api/config/general');
  document.getElementById('owner_qq').value = g.owner_qq;
  document.getElementById('prob').value = g.group_reply_probability;
  document.getElementById('qreply').checked = g.group_question_reply;
  document.getElementById('ctx_limit').value = g.group_context_limit;
  document.getElementById('growth_on').checked = g.growth_enabled;
  document.getElementById('growth_interval').value = g.growth_interval;
  document.getElementById('owner_directives').value = g.owner_directives || '';
}

async function loadGlobal() {
  const p = await j('/api/persona/global');
  document.getElementById('g_name').value = p.bot_name || '';
  document.getElementById('g_identity').value = p.base_identity || '';
  document.getElementById('g_tone').value = p.base_tone || '';
  document.getElementById('g_notes').value = p.evolved_notes || '';
}

async function loadPersonas() {
  const list = await j('/api/personas');
  const body = document.querySelector('#personaTable tbody');
  body.innerHTML = list.map(p => `<tr><td>${p.id}</td><td>${p.name}</td><td class="wrap">${(p.tone||'').slice(0,40)}</td></tr>`).join('')
    || '<tr><td colspan="3" class="muted">还没有独立人设，默认使用全局人设</td></tr>';
}

async function loadGrowth() {
  const list = await j('/api/growth?limit=12');
  document.getElementById('growthList').innerHTML = list.length
    ? list.map(n => `<div class="muted">· ${n.content}</div>`).join('')
    : '<span class="muted">还没有成长笔记</span>';
}

async function saveApi() {
  const body = { base_url: val('base_url'), api_key: document.getElementById('api_key').value, model: val('model') };
  if (!body.api_key) { alert('请在 API Key 框里填入新密钥，留空不会覆盖'); return; }
  await j('/api/config', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
  document.getElementById('api_key').value = ''; await loadApi(); alert('已保存');
}

async function saveGeneral() {
  const body = {
    owner_qq: val('owner_qq'),
    group_reply_probability: parseFloat(val('prob')),
    group_question_reply: document.getElementById('qreply').checked,
    group_context_limit: parseInt(val('ctx_limit'), 10),
    growth_enabled: document.getElementById('growth_on').checked,
    growth_interval: parseInt(val('growth_interval'), 10),
    owner_directives: val('owner_directives'),
  };
  await j('/api/config/general', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
  alert('策略已保存'); await loadGeneral();
}

async function saveGlobal() {
  const body = { bot_name: val('g_name'), base_identity: val('g_identity'), base_tone: val('g_tone'), evolved_notes: val('g_notes') };
  await j('/api/persona/global', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
  alert('全局人设已保存');
}

async function savePersona() {
  const body = { name: val('p_name'), identity: val('p_identity'), tone: val('p_tone'),
                 background: val('p_background'), memory_file: val('p_memory_file') };
  if (!body.name) { alert('请填写人设名字'); return; }
  if (val('p_id')) {
    await j('/api/personas/' + val('p_id'), {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
  } else {
    await j('/api/personas', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
  }
  await loadPersonas(); await loadStats(); alert('人设已保存');
}

async function bindPersona() {
  const pid = val('bind_persona');
  const body = { user_id: val('bind_user'), persona_id: pid ? parseInt(pid,10) : null };
  if (!body.user_id) { alert('请填写要绑定的作用域'); return; }
  await j('/api/personas/assign', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
  alert('已绑定');
}

async function addGrowth() {
  if (!val('growth_text')) { return; }
  await j('/api/growth', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({content: val('growth_text')})});
  document.getElementById('growth_text').value = ''; await loadGrowth(); await loadStats();
}

async function sendQQ() {
  const body = { target_type: val('msg_type'), target_id: parseInt(val('target_id'),10), message: val('send_text') };
  await j('/api/qq/send', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
  alert('已提交');
}

loadStats(); loadApi(); loadGeneral(); loadGlobal(); loadPersonas(); loadGrowth();
</script>
</body>
</html>
"""
