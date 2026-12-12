<?php
declare(strict_types=1);
/**
 * SinAI 开放平台 · 文档站首页（纯 PHP + 原生前端，无框架）
 * --------------------------------------------------------------------------
 * 与 api.php 同源（默认 http://127.0.0.1:8001）。文档存 data/pages/*.md，
 * 由 api.php 提供读写接口；本页只负责浏览与展示，所有文档处理都在 PHP 端完成。
 * 读公开；新增/编辑/删除需登录且为管理员（首个注册用户自动成为管理员）。
 * Markdown 渲染用 vendor/marked.min.js + vendor/purify.min.js（XSS 过滤）。
 */
?>
<!doctype html>
<html lang="zh-CN" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="strict-origin-when-cross-origin">
<title>SinAI 文档中心</title>
<link rel="stylesheet" href="vendor/style.css">
<script>try{document.documentElement.dataset.theme=localStorage.getItem('sinai_docs_theme')||'dark';}catch(e){}</script>
</head>
<body>
<div class="app">
  <aside class="sidebar">
    <div class="brand">
      <div class="brand-mark">S</div>
      <div class="brand-text"><strong>SinAI Docs</strong><span>开放平台文档中心</span></div>
    </div>

    <div class="search-wrap">
      <svg class="search-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M21 21l-4.35-4.35m2.35-6.65a7 7 0 11-14 0 7 7 0 0114 0z"/></svg>
      <input id="searchInput" type="search" placeholder="搜索文档..." autocomplete="off" aria-label="搜索文档">
    </div>

    <div class="side-actions"><button id="newBtn" class="btn btn-primary btn-block hidden">＋ 新建文档</button></div>
    <div id="loginHint" class="login-hint hidden">登录后可新建、编辑、删除文档<button id="hintLoginBtn" class="btn btn-primary btn-block">🔑 登录以编辑</button></div>

    <nav id="nav" class="nav" aria-label="文档导航">
      <div class="nav-placeholder">正在加载文档...</div>
    </nav>

    <div class="side-footer">
      <div class="auth-row">
        <span class="dot" id="authDot"></span>
        <span id="authStatus">未登录 · 仅可阅读</span>
        <button id="logoutBtn" class="icon-btn hidden" title="退出登录">⏻</button>
      </div>
      <button id="authBtn" class="btn btn-outline btn-block">登录 / 注册</button>
    </div>
  </aside>

  <main class="main">
    <header class="topbar">
      <div class="breadcrumb"><span id="crumbGroup">文档</span><span class="sep">/</span><strong id="crumbTitle">正在加载...</strong></div>
      <div class="top-actions">
        <button id="themeBtn" class="btn btn-ghost" title="切换主题">🌙</button>
        <a class="btn btn-ghost" href="http://127.0.0.1:8765/console" title="打开控制台">控制台 ↗</a>
        <button id="historyBtn" class="btn btn-ghost hidden" title="查看历史版本">历史</button>
        <button id="deleteBtn" class="btn btn-ghost btn-danger-ghost hidden" title="删除这篇文档">删除</button>
        <button id="editBtn" class="btn btn-primary hidden">编辑</button>
      </div>
    </header>

    <div class="content-grid">
      <article id="view" class="view markdown-body">
        <div class="loading">正在加载文档...</div>
      </article>
      <aside id="toc" class="toc hidden" aria-label="本页目录">
        <div class="toc-title">本页目录</div>
        <div id="tocList" class="toc-list"></div>
      </aside>
    </div>
  </main>
</div>

<!-- 编辑器 -->
<section id="editor" class="editor hidden" aria-label="文档编辑器">
  <div class="editor-head">
    <div class="editor-fields">
      <label class="field"><span>页面 ID</span><input id="pageIdInput" class="input" type="text" placeholder="例如 doc-quickstart" autocomplete="off"></label>
      <label class="field field-grow"><span>标题</span><input id="titleInput" class="input" type="text" placeholder="文档标题" autocomplete="off"></label>
      <label class="field field-grow"><span>分组</span><input id="groupInput" class="input" type="text" placeholder="例如 开始使用" autocomplete="off"></label>
      <label class="field field-grow"><span>标签</span><input id="tagsInput" class="input" type="text" placeholder="用逗号分隔"></label>
    </div>
    <div class="editor-tools">
      <button id="previewBtn" class="btn btn-ghost">预览</button>
      <button id="cancelBtn" class="btn btn-ghost">取消</button>
      <button id="saveBtn" class="btn btn-primary">保存</button>
    </div>
  </div>
  <div class="editor-body">
    <textarea id="editorTextarea" spellcheck="false" placeholder="在这里用 Markdown 写文档..."></textarea>
    <div id="previewPane" class="preview-pane markdown-body hidden"></div>
  </div>
</section>

<!-- 历史版本 -->
<div id="historyMask" class="mask hidden">
  <div class="dialog">
    <div class="dialog-head"><strong id="historyTitle">历史版本</strong><button id="historyClose" class="icon-btn">✕</button></div>
    <div id="historyList" class="history-list"></div>
  </div>
</div>

<!-- 登录/注册 -->
<div id="authMask" class="mask hidden">
  <div class="dialog auth-dialog">
    <div class="dialog-head"><strong>SinAI 文档中心</strong><button id="authClose" class="icon-btn">✕</button></div>
    <div class="auth-tabs">
      <button id="tabLogin" class="active">登录</button>
      <button id="tabReg">注册</button>
    </div>
    <label class="field"><span>用户名</span><input id="authUser" class="input" type="text" autocomplete="username"></label>
    <label class="field"><span>密码</span><input id="authPass" class="input" type="password" autocomplete="current-password"></label>
    <div id="authErr" class="auth-err"></div>
    <button id="authSubmit" class="btn btn-primary btn-block">登录</button>
    <div class="auth-hint">账号与控制台通用。首个注册用户自动成为管理员，可新建/编辑/删除文档。</div>
  </div>
</div>

<div id="toast" class="toast hidden"></div>

<script src="vendor/marked.min.js"></script>
<script src="vendor/purify.min.js"></script>
<script>
(function(){
  'use strict';
  var API = 'api.php';
  var SESSION_KEY = 'sinai_docs_session';
  var token = '';
  var me = null;
  var docs = [];
  var curDoc = null;
  var authMode = 'login';

  function $(id){ return document.getElementById(id); }
  function esc(s){ return String(s==null?'':s).replace(/[&<>"']/g,function(c){
    return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]; }); }
  function toast(msg, isErr){
    var t=$('toast'); t.textContent=msg; t.className='toast'+(isErr?' err':'');
    clearTimeout(t._timer); t._timer=setTimeout(function(){ t.className='toast hidden'; },2600);
  }

  async function api(action, options, params){
    var opt = Object.assign({}, options||{});
    opt.headers = Object.assign({}, opt.headers||{});
    if(token) opt.headers['Authorization']='Bearer '+token;
    if(opt.body && typeof opt.body!=='string'){
      opt.headers['Content-Type']='application/json';
      opt.body=JSON.stringify(opt.body);
    }
    var url = API+'?action='+encodeURIComponent(action);
    Object.keys(params||{}).forEach(function(k){
      url += '&'+encodeURIComponent(k)+'='+encodeURIComponent(params[k]);
    });
    var r = await fetch(url, opt);
    var d={}; try{ d=await r.json(); }catch(e){}
    if(!r.ok || d.ok===false) throw new Error(d.error||('HTTP '+r.status));
    return d;
  }

  function renderMd(md){
    if(typeof marked==='undefined') return '<div class="doc-empty">Markdown 渲染库未加载（vendor/marked.min.js）</div>';
    var html = marked.parse(md||'');
    return (typeof DOMPurify!=='undefined') ? DOMPurify.sanitize(html) : html;
  }

  function buildToc(){
    var heads = $('view').querySelectorAll('h1,h2,h3,h4');
    if(!heads.length){ $('toc').classList.add('hidden'); return; }
    $('toc').classList.remove('hidden');
    $('tocList').innerHTML = Array.prototype.map.call(heads,function(h,i){
      if(!h.id) h.id='sec-'+i;
      var lvl=parseInt(h.tagName.slice(1),10)-1;
      return '<a href="#'+h.id+'" data-anchor="'+h.id+'" style="padding-left:'+(lvl*12+8)+'px">'+esc(h.textContent)+'</a>';
    }).join('');
    $('tocList').querySelectorAll('a').forEach(function(a){
      a.onclick=function(e){ e.preventDefault(); var el=$(a.dataset.anchor); if(el) el.scrollIntoView({behavior:'smooth'}); };
    });
  }

  function bindCodeCopy(){
    $('view').querySelectorAll('pre').forEach(function(pre){
      pre.style.cursor='pointer'; pre.title='点击复制';
      pre.onclick=async function(){
        var text=pre.innerText;
        try{ await navigator.clipboard.writeText(text); }
        catch(e){ var ta=document.createElement('textarea'); ta.value=text; document.body.appendChild(ta);
          ta.select(); document.execCommand('copy'); document.body.removeChild(ta); }
        toast('代码已复制');
      };
    });
  }

  function renderNav(list){
    var nav=$('nav');
    if(!list.length){ nav.innerHTML='<div class="nav-placeholder">还没有文档</div>'; return; }
    var groups=[];
    list.forEach(function(p){ var g=p.group||'其他'; if(groups.indexOf(g)<0) groups.push(g); });
    nav.innerHTML=groups.map(function(g){
      return '<div class="grp">'+esc(g)+'</div>'+
        list.filter(function(p){return (p.group||'其他')===g;}).map(function(p){
          return '<a data-doc="'+esc(p.id)+'">'+esc(p.title||p.id)+'</a>';
        }).join('');
    }).join('');
    nav.querySelectorAll('a[data-doc]').forEach(function(a){ a.onclick=function(){ openDoc(a.dataset.doc); }; });
    markActive();
  }
  function markActive(){
    $('nav').querySelectorAll('a[data-doc]').forEach(function(a){
      a.classList.toggle('active', a.dataset.doc===(curDoc||'')); });
  }

  async function loadDocs(){
    try{
      var d=await api('list');
      docs=d.pages||[];
      renderNav(docs);
      $('newBtn').classList.toggle('hidden', !(me && me.is_admin));
      if(docs.length) openDoc(docs[0].id);
      else $('view').innerHTML='<div class="doc-empty">还没有文档，管理员可点左侧「新建文档」创建第一篇。</div>';
    }catch(e){
      $('view').innerHTML='<div class="doc-empty">文档服务不可用：'+esc(e.message)+
        '<br>请确认 PHP 文档服务已在 8001 端口启动。</div>';
    }
  }

  async function openDoc(id){
    try{
      var r=await fetch(API+'?action=get&page='+encodeURIComponent(id),
        {headers: token?{'Authorization':'Bearer '+token}:{}});
      var d=await r.json();
      if(!r.ok||d.ok===false) throw new Error(d.error||'加载失败');
      curDoc=id;
      var meta=d.meta||{};
      $('view').innerHTML=renderMd(d.content);
      $('crumbGroup').textContent=meta.group||'文档';
      $('crumbTitle').textContent=meta.title||id;
      document.title=(meta.title||id)+' · SinAI 文档中心';
      var canEdit=!!(me && me.is_admin);
      $('editBtn').classList.toggle('hidden',!canEdit);
      $('deleteBtn').classList.toggle('hidden',!canEdit);
      $('historyBtn').classList.toggle('hidden',!canEdit);
      markActive();
      buildToc(); bindCodeCopy();
      window.scrollTo(0,0); $('view').scrollTop=0;
    }catch(e){ toast('文档加载失败：'+e.message,true); }
  }

  // 搜索：调用后端 search，渲染结果列表
  var searchTimer=null;
  $('searchInput').oninput=function(e){
    clearTimeout(searchTimer);
    var q=e.target.value.trim();
    if(!q){ renderNav(docs); return; }
    searchTimer=setTimeout(async function(){
      try{
        var d=await api('search', {}, {q:q});
        var rs=d.results||[];
        var nav=$('nav');
        nav.innerHTML= rs.length
          ? '<div class="grp">搜索结果 · '+rs.length+'</div>'+rs.map(function(p){
              return '<a data-doc="'+esc(p.id)+'">'+esc(p.title)+'</a>'; }).join('')
          : '<div class="nav-placeholder">没有匹配的文档</div>';
        nav.querySelectorAll('a[data-doc]').forEach(function(a){ a.onclick=function(){ openDoc(a.dataset.doc); }; });
      }catch(err){ toast('搜索失败：'+err.message,true); }
    },220);
  };

  // 编辑器
  var editingNew=false;
  function openEditor(doc){
    editingNew=!doc;
    $('pageIdInput').value=doc?doc.id:'';
    $('pageIdInput').disabled=!!doc;
    $('titleInput').value=doc?(doc.meta?.title||doc.title||doc.id):'';
    $('groupInput').value=doc?(doc.meta?.group||doc.group||'其他'):'其他';
    $('tagsInput').value=doc?((doc.meta?.tags||[]).join(',')):'';
    $('editorTextarea').value=doc?(doc.rawContent||''):'# 新文档\n\n开始编写...';
    $('previewPane').classList.add('hidden');
    $('editorTextarea').classList.remove('hidden');
    $('editor').classList.remove('hidden');
    $('editorTextarea').focus();
  }
  function closeEditor(){ $('editor').classList.add('hidden'); }
  $('cancelBtn').onclick=closeEditor;
  $('previewBtn').onclick=function(){
    var p=$('previewPane'), ta=$('editorTextarea');
    if(p.classList.contains('hidden')){
      p.innerHTML=renderMd(ta.value); p.classList.remove('hidden'); ta.classList.add('hidden');
      $('previewBtn').textContent='编辑';
    }else{ p.classList.add('hidden'); ta.classList.remove('hidden'); $('previewBtn').textContent='预览'; }
  };
  $('newBtn').onclick=function(){ openEditor(null); };
  $('editBtn').onclick=async function(){
    if(!curDoc) return;
    try{
      var d=await api('get', {}, {page:curDoc});
      var meta=(docs.find(function(p){return p.id===curDoc;})||{});
      openEditor({id:curDoc,title:meta.title,group:meta.group,meta:d.meta,rawContent:d.content});
    }catch(e){ toast('读取文档失败：'+e.message,true); }
  };
  $('deleteBtn').onclick=async function(){
    if(!curDoc) return;
    if(!confirm('确定删除文档「'+curDoc+'」？历史版本也会一并删除，无法恢复。')) return;
    try{ await api('delete',{method:'POST',body:{page:curDoc}});
      toast('已删除'); curDoc=null; loadDocs();
    }catch(e){ toast('删除失败：'+e.message,true); }
  };
  $('saveBtn').onclick=async function(){
    var id=$('pageIdInput').value.trim();
    var title=$('titleInput').value.trim();
    var group=$('groupInput').value.trim()||'其他';
    var tags=$('tagsInput').value.trim();
    var content=$('editorTextarea').value;
    if(!id||!/^[A-Za-z0-9_-]{1,64}$/.test(id)){ toast('页面 ID 只能是字母、数字、_、-（1~64 位）',true); return; }
    if(!content.trim()){ toast('文档内容不能为空',true); return; }
    var btn=$('saveBtn'); btn.disabled=true; btn.textContent='保存中…';
    try{
      await api('save',{method:'POST',body:{page:id,title:title,group:group,tags:tags,content:content}});
      closeEditor(); toast(editingNew?'文档已创建':'文档已保存');
      await loadDocs(); openDoc(id);
    }catch(e){ toast('保存失败：'+e.message,true); }
    finally{ btn.disabled=false; btn.textContent='保存'; }
  };

  // 历史版本
  $('historyBtn').onclick=async function(){
    if(!curDoc) return;
    try{
      var d=await api('history', {}, {page:curDoc});
      var vs=d.versions||[];
      $('historyTitle').textContent='历史版本 · '+curDoc;
      $('historyList').innerHTML= vs.length ? vs.map(function(v){
        return '<div class="history-item"><span>'+esc(v.time)+'</span><small>'+v.size+' B</small>'+
          '<button class="btn btn-ghost" data-v="'+esc(v.name)+'">查看</button></div>'; }).join('')
        : '<div class="doc-empty">还没有历史版本（保存修改后会自动生成）。</div>';
      $('historyList').querySelectorAll('button[data-v]').forEach(function(b){
        b.onclick=async function(){
          try{
            var dd=await api('get', {}, {page:curDoc, version:b.dataset.v});
            $('view').innerHTML=renderMd(dd.content);
            $('historyMask').classList.add('hidden');
            toast('正在预览历史版本（只读）');
          }catch(e){ toast('读取历史版本失败：'+e.message,true); }
        };
      });
      $('historyMask').classList.remove('hidden');
    }catch(e){ toast('加载历史失败：'+e.message,true); }
  };
  $('historyClose').onclick=function(){ $('historyMask').classList.add('hidden'); };
  $('historyMask').onclick=function(e){ if(e.target===$('historyMask')) $('historyMask').classList.add('hidden'); };

  // 登录 / 注册
  function setAuthMode(mode){
    authMode=mode;
    $('tabLogin').classList.toggle('active',mode==='login');
    $('tabReg').classList.toggle('active',mode==='reg');
    $('authSubmit').textContent=mode==='login'?'登录':'注册';
    $('authErr').textContent='';
  }
  $('tabLogin').onclick=function(){ setAuthMode('login'); };
  $('tabReg').onclick=function(){ setAuthMode('reg'); };
  $('authBtn').onclick=function(){ setAuthMode('login'); $('authMask').classList.remove('hidden'); };
  $('authClose').onclick=function(){ $('authMask').classList.add('hidden'); };
  $('authMask').onclick=function(e){ if(e.target===$('authMask')) $('authMask').classList.add('hidden'); };
  $('authSubmit').onclick=async function(){
    var u=$('authUser').value.trim(), p=$('authPass').value;
    if(!u||!p){ $('authErr').textContent='请输入用户名和密码'; return; }
    var btn=$('authSubmit'); btn.disabled=true; btn.textContent='请稍候…'; $('authErr').textContent='';
    try{
      var d=await api(authMode==='login'?'login':'register',{method:'POST',body:{username:u,password:p}});
      token=d.token; me=d.user;
      try{ localStorage.setItem(SESSION_KEY,token); }catch(e){}
      $('authMask').classList.add('hidden');
      applyAuth(); toast('欢迎，'+me.username);
      await loadDocs();
    }catch(e){ $('authErr').textContent=e.message; }
    finally{ btn.disabled=false; btn.textContent=authMode==='login'?'登录':'注册'; }
  };
  $('logoutBtn').onclick=async function(){
    try{ await api('logout',{method:'POST'}); }catch(e){}
    token=''; me=null;
    try{ localStorage.removeItem(SESSION_KEY); }catch(e){}
    applyAuth(); loadDocs(); toast('已退出登录');
  };

  function applyAuth(){
    var isAdmin=!!(me&&me.is_admin);
    $('authStatus').textContent=me?(me.username+(isAdmin?' · 管理员':' · 非管理员')):'未登录 · 仅可阅读';
    $('authBtn').classList.toggle('hidden',!!me);
    $('logoutBtn').classList.toggle('hidden',!me);
    $('newBtn').classList.toggle('hidden',!isAdmin);
    // 登录提示：未登录时引导登录；已登录但非管理员时说明只有管理员能改
    var hint=$('loginHint');
    hint.classList.toggle('hidden', isAdmin);
    if(!me) hint.innerHTML='登录后可阅读文档；仅管理员可新建/编辑<button id="hintLoginBtn" class="btn btn-primary btn-block">🔑 登录</button>';
    else hint.innerHTML='当前账号不是管理员，仅可阅读；文档编辑需管理员账号';
    if(!me) $('hintLoginBtn').onclick=function(){ setAuthMode('login'); $('authMask').classList.remove('hidden'); };
  }

  // 主题
  $('themeBtn').onclick=function(){
    var cur=document.documentElement.dataset.theme||'dark';
    var next=cur==='dark'?'light':'dark';
    document.documentElement.dataset.theme=next;
    try{ localStorage.setItem('sinai_docs_theme',next); }catch(e){}
    $('themeBtn').textContent=next==='dark'?'🌙':'☀️';
  };
  $('themeBtn').textContent=(document.documentElement.dataset.theme==='dark')?'🌙':'☀️';

  (async function boot(){
    try{ token=localStorage.getItem(SESSION_KEY)||''; }catch(e){}
    if(token){
      try{ var d=await api('me'); me=d.user; token=me?token:''; if(!me) localStorage.removeItem(SESSION_KEY); }
      catch(e){ token=''; }
    }
    applyAuth();
    loadDocs();
  })();
})();
</script>
</body>
</html>
