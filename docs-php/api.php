<?php
declare(strict_types=1);

/**
 * SinAI 开放平台 · 文档后端 API（纯 PHP 8.x，无框架，参考 WebWiki 的文件型方案）
 * --------------------------------------------------------------------------
 * 文档存 data/pages/*.md，索引 data/index.json，历史版本 data/history/。
 * 读公开；写（新增/编辑/删除）需要 SinAI 登录会话且为管理员。
 *
 * 鉴权复用主服务 data/api_users.json 的 sessions 映射：
 *   浏览器 sessionStorage 里的 sess-… token 用 Authorization: Bearer 传来，
 *   PHP 读同一份文件校验 token → 用户名 → is_admin。用户无需二次登录。
 *
 * 跨端口部署（本服务 8001，主服务 8765）故带 CORS：只允许同源 localhost 访问。
 *
 * 端点：
 *   GET  api.php?action=list              文档列表（公开）
 *   GET  api.php?action=get&page=id       读取一篇（公开，可 &version= 读历史）
 *   GET  api.php?action=history&page=id   历史版本列表（公开）
 *   GET  api.php?action=search&q=...      搜索（公开）
 *   GET  api.php?action=me                当前身份 + 是否管理员（需 token）
 *   POST api.php?action=save  {page,title,group,tags,content}   保存（管理员）
 *   POST api.php?action=delete {page}                          删除（管理员）
 */

const ROOT        = __DIR__;
const DATA_DIR    = ROOT . '/data';
const PAGES_DIR   = DATA_DIR . '/pages';
const HISTORY_DIR = DATA_DIR . '/history';
const INDEX_FILE  = DATA_DIR . '/index.json';
const LOCK_FILE   = DATA_DIR . '/.lock';

// 主服务的账号文件（复用会话与管理员标记）。
// 本机默认 ROOT/../data/api_users.json；分离部署时用环境变量 SINAI_USERS_FILE
// 指向共享目录挂载点（与 AI 服务器读写同一份文件）。
$usersEnv = getenv('SINAI_USERS_FILE');
define('SINAI_USERS', ($usersEnv !== false && trim($usersEnv) !== '')
    ? $usersEnv
    : ROOT . '/../data/api_users.json');

// CORS 允许来源：本机默认四个；分离部署时用环境变量 SINAI_CORS_ORIGINS
// （逗号分隔，如 https://docs.example.com）覆盖，防止外部站点借 CORS 读写。
$originsEnv = getenv('SINAI_CORS_ORIGINS');
if ($originsEnv !== false && trim($originsEnv) !== '') {
    define('ALLOWED_ORIGINS', array_values(array_filter(
        array_map('trim', explode(',', $originsEnv)), static fn($o) => $o !== '')));
} else {
    define('ALLOWED_ORIGINS', [
        'http://127.0.0.1:8765', 'http://localhost:8765',
        'http://127.0.0.1:8001', 'http://localhost:8001',
    ]);
}

header('Content-Type: application/json; charset=utf-8');
header('X-Content-Type-Options: nosniff');
header('X-Frame-Options: SAMEORIGIN');
header('Cache-Control: no-store, no-cache, must-revalidate, max-age=0');

$origin = $_SERVER['HTTP_ORIGIN'] ?? '';
if (in_array('*', ALLOWED_ORIGINS, true) ||
    ($origin !== '' && in_array($origin, ALLOWED_ORIGINS, true))) {
    header('Access-Control-Allow-Origin: ' . $origin);
    header('Vary: Origin');
    header('Access-Control-Allow-Credentials: true');
    header('Access-Control-Allow-Headers: Content-Type, Authorization');
    header('Access-Control-Allow-Methods: GET, POST, OPTIONS');
}
if (($_SERVER['REQUEST_METHOD'] ?? '') === 'OPTIONS') {
    http_response_code(204);
    exit;
}

function now(): string
{
    return gmdate('Y-m-d\TH:i:s\Z');
}

function respond(array $data, int $status = 200): void
{
    http_response_code($status);
    echo json_encode($data, JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES);
    exit;
}

function fail(int $status, string $message): void
{
    respond(['ok' => false, 'error' => $message], $status);
}

function ensureDir(string $dir): void
{
    if (!is_dir($dir) && !@mkdir($dir, 0775, true) && !is_dir($dir)) {
        fail(500, '无法创建目录：' . basename($dir));
    }
}

function ensureDirs(): void
{
    ensureDir(DATA_DIR);
    ensureDir(PAGES_DIR);
    ensureDir(HISTORY_DIR);
}

/** 校验并规范化页面 ID，防路径穿越与保留名 */
function cleanId(string $id): string
{
    $id = trim($id);
    if ($id === '' || !preg_match('/^[A-Za-z0-9_-]{1,64}$/', $id)) {
        fail(400, '页面 ID 只能包含字母、数字、下划线和短横线，且不超过 64 个字符');
    }
    if (preg_match('/^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])$/i', $id)) {
        fail(400, '该页面 ID 是系统保留名称');
    }
    return $id;
}

function pagePath(string $id): string
{
    return PAGES_DIR . '/' . $id . '.md';
}

function requestBody(): array
{
    static $cache = null;
    if ($cache !== null) {
        return $cache;
    }
    $ct = $_SERVER['CONTENT_TYPE'] ?? '';
    if (stripos($ct, 'application/json') !== false) {
        $data = json_decode((string) file_get_contents('php://input'), true);
        $cache = is_array($data) ? $data : [];
    } else {
        $cache = $_POST;
    }
    return $cache;
}

function readIndex(): array
{
    ensureDirs();
    if (!is_file(INDEX_FILE)) {
        return ['pages' => []];
    }
    $data = json_decode((string) file_get_contents(INDEX_FILE), true);
    if (!is_array($data) || !isset($data['pages']) || !is_array($data['pages'])) {
        return ['pages' => []];
    }
    return $data;
}

function writeIndex(array $index): void
{
    $json = json_encode($index, JSON_PRETTY_PRINT | JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES);
    if ($json === false) {
        fail(500, '索引编码失败');
    }
    $tmp = INDEX_FILE . '.tmp.' . bin2hex(random_bytes(6));
    if (@file_put_contents($tmp, $json, LOCK_EX) === false || !@rename($tmp, INDEX_FILE)) {
        @unlink($tmp);
        fail(500, '无法写入索引');
    }
}

/** 加文件锁执行写操作 */
function withLock(callable $fn)
{
    ensureDirs();
    $fp = @fopen(LOCK_FILE, 'c');
    if ($fp === false) {
        fail(500, '无法打开锁文件');
    }
    try {
        if (!flock($fp, LOCK_EX)) {
            fail(500, '无法获取文件锁');
        }
        return $fn();
    } finally {
        @flock($fp, LOCK_UN);
        fclose($fp);
    }
}

/** 解析 frontmatter：title / group / tags / order */
function parseFrontmatter(string $content): array
{
    $meta = ['title' => '', 'group' => '', 'tags' => [], 'order' => 0];
    if (preg_match('/^---\r?\n(.*?)\r?\n---\r?\n?/s', $content, $m)) {
        foreach (explode("\n", $m[1]) as $line) {
            $line = trim($line);
            if (preg_match('/^title:\s*(.+)$/i', $line, $mm)) {
                $meta['title'] = trim($mm[1], " \t\"'");
            } elseif (preg_match('/^group:\s*(.+)$/i', $line, $mm)) {
                $meta['group'] = trim($mm[1], " \t\"'");
            } elseif (preg_match('/^tags:\s*\[(.*)\]$/i', $line, $mm)) {
                $meta['tags'] = array_values(array_filter(
                    array_map('trim', explode(',', $mm[1])),
                    static fn($t) => $t !== ''
                ));
            } elseif (preg_match('/^order:\s*(\d+)$/i', $line, $mm)) {
                $meta['order'] = (int) $mm[1];
            }
        }
    }
    if ($meta['title'] === '' && preg_match('/^#\s+(.+)$/m', $content, $mm)) {
        $meta['title'] = trim($mm[1]);
    }
    return $meta;
}

/**
 * 从 Bearer 头取会话 token，读主服务账号文件校验管理员。
 * 返回 ['username'=>, 'is_admin'=>] 或 null。
 */
function currentUser(): ?array
{
    $header = $_SERVER['HTTP_AUTHORIZATION'] ?? '';
    if (!preg_match('/^Bearer\s+(sess-[A-Za-z0-9_-]+)$/i', trim($header), $m)) {
        return null;
    }
    $token = $m[1];
    if (!is_file(SINAI_USERS)) {
        return null;
    }
    $data = json_decode((string) file_get_contents(SINAI_USERS), true);
    if (!is_array($data)) {
        return null;
    }
    $sessions = is_array($data['sessions'] ?? null) ? $data['sessions'] : [];
    $username = $sessions[$token] ?? null;
    if (!is_string($username) || $username === '') {
        return null;
    }
    $isAdmin = false;
    foreach ($data['users'] ?? [] as $u) {
        if (is_array($u) && ($u['username'] ?? '') === $username) {
            $isAdmin = !empty($u['is_admin']);
            break;
        }
    }
    return ['username' => $username, 'is_admin' => $isAdmin];
}

/* ---------- 账号：与 Python 主服务共用 data/api_users.json ---------- */

/** 读取主服务账号文件 */
function readUsers(): array
{
    if (!is_file(SINAI_USERS)) {
        return ['users' => [], 'sessions' => []];
    }
    $data = json_decode((string) file_get_contents(SINAI_USERS), true);
    if (!is_array($data)) {
        return ['users' => [], 'sessions' => []];
    }
    return [
        'users' => is_array($data['users'] ?? null) ? $data['users'] : [],
        'sessions' => is_array($data['sessions'] ?? null) ? $data['sessions'] : [],
    ];
}

/** 原子写回账号文件 */
function writeUsers(array $data): void
{
    $json = json_encode($data, JSON_PRETTY_PRINT | JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES);
    if ($json === false) {
        fail(500, '账号数据编码失败');
    }
    $dir = dirname(SINAI_USERS);
    if (!is_dir($dir) && !@mkdir($dir, 0775, true) && !is_dir($dir)) {
        fail(500, '无法创建账号目录');
    }
    $tmp = SINAI_USERS . '.php-tmp.' . bin2hex(random_bytes(6));
    if (@file_put_contents($tmp, $json, LOCK_EX) === false || !@rename($tmp, SINAI_USERS)) {
        @unlink($tmp);
        fail(500, '无法写入账号数据');
    }
}

/** 与 Python 侧完全一致的 PBKDF2-HMAC-SHA256：200000 轮、32 字节、base64 */
function passwordHash(string $password, string $saltBase64): string
{
    $salt = base64_decode($saltBase64, true);
    if ($salt === false) {
        return '';
    }
    return base64_encode(hash_pbkdf2('sha256', $password, $salt, 200000, 32, true));
}

/** 生成 sess- 会话 token（与 Python secrets.token_urlsafe(32) 等价） */
function newSessionToken(): string
{
    return 'sess-' . rtrim(strtr(base64_encode(random_bytes(32)), '+/', '-_'), '=');
}

function validUserName(string $name): bool
{
    $len = function_exists('mb_strlen') ? mb_strlen($name, 'UTF-8') : strlen($name);
    return $len >= 3 && $len <= 20 && preg_match('/^[A-Za-z0-9_-]+$/', $name) === 1;
}

function publicUser(array $record): array
{
    return [
        'username' => $record['username'],
        'is_admin' => !empty($record['is_admin']),
        'created' => $record['created'] ?? 0,
    ];
}

/** 文档后台：任何已登录用户都可增删改文档（参考 WebWiki 的登录即可编辑） */
function requireUser(): array
{
    $user = currentUser();
    if ($user === null) {
        fail(401, '请先登录后再编辑文档');
    }
    return $user;
}

function requireAdmin(): array
{
    $user = currentUser();
    if ($user === null) {
        fail(401, '请先登录 SinAI 控制台');
    }
    if (!$user['is_admin']) {
        fail(403, '只有管理员可以执行此操作');
    }
    return $user;
}

function requirePost(): void
{
    if (($_SERVER['REQUEST_METHOD'] ?? 'GET') !== 'POST') {
        fail(405, '仅支持 POST 请求');
    }
}

function makeSnippet(string $content, string $query): string
{
    $text = preg_replace('/\s+/u', ' ', trim($content)) ?? trim($content);
    if ($query !== '' && preg_match('/.{0,60}' . preg_quote($query, '/') . '.{0,80}/iu', $text, $m)) {
        return $m[0];
    }
    return function_exists('mb_substr') ? mb_substr($text, 0, 140) : substr($text, 0, 140);
}

function pruneHistory(string $id): void
{
    $keep = 20;
    // glob 不支持 preg_quote 的反斜杠转义；id 已限定 [A-Za-z0-9_-]，直接用安全
    $files = glob(HISTORY_DIR . '/' . $id . '.*.md') ?: [];
    if (count($files) <= $keep) {
        return;
    }
    usort($files, static fn($a, $b) => filemtime($b) <=> filemtime($a));
    foreach (array_slice($files, $keep) as $old) {
        @unlink($old);
    }
}

ensureDirs();
$action = (string) ($_GET['action'] ?? $_POST['action'] ?? '');

switch ($action) {

    case 'me':
        respond(['ok' => true, 'user' => currentUser()]);

    /* ---------- 注册（公开，首个用户自动成为管理员） ---------- */
    case 'register':
        requirePost();
        $body = requestBody();
        $username = trim((string) ($body['username'] ?? ''));
        $password = (string) ($body['password'] ?? '');
        if (!validUserName($username)) {
            fail(400, '用户名需 3~20 位字母、数字、下划线或短横线');
        }
        if (mb_strlen($password, 'UTF-8') < 6) {
            fail(400, '密码至少 6 位');
        }
        $result = withLock(function () use ($username, $password) {
            $data = readUsers();
            foreach ($data['users'] as $u) {
                if (is_array($u) && ($u['username'] ?? '') === $username) {
                    fail(409, '用户名已存在');
                }
            }
            $salt = base64_encode(random_bytes(16));
            $record = [
                'username' => $username,
                'salt' => $salt,
                'hash' => passwordHash($password, $salt),
                'created' => time(),
                'is_admin' => count($data['users']) === 0,
            ];
            $data['users'][] = $record;
            $token = newSessionToken();
            $data['sessions'][$token] = $username;
            writeUsers($data);
            return ['ok' => true, 'token' => $token, 'user' => publicUser($record)];
        });
        respond($result);

    /* ---------- 登录（公开） ---------- */
    case 'login':
        requirePost();
        $body = requestBody();
        $username = trim((string) ($body['username'] ?? ''));
        $password = (string) ($body['password'] ?? '');
        $data = readUsers();
        $record = null;
        foreach ($data['users'] as $u) {
            if (is_array($u) && ($u['username'] ?? '') === $username) {
                $record = $u;
                break;
            }
        }
        if ($record === null || !hash_equals((string) ($record['hash'] ?? ''),
                passwordHash($password, (string) ($record['salt'] ?? '')))) {
            fail(401, '用户名或密码错误');
        }
        $token = newSessionToken();
        withLock(function () use ($token, $username) {
            $data = readUsers();
            $data['sessions'][$token] = $username;
            writeUsers($data);
        });
        respond(['ok' => true, 'token' => $token, 'user' => publicUser($record)]);

    /* ---------- 登出（需会话） ---------- */
    case 'logout':
        requirePost();
        $header = $_SERVER['HTTP_AUTHORIZATION'] ?? '';
        if (preg_match('/^Bearer\s+(sess-[A-Za-z0-9_-]+)$/i', trim($header), $m)) {
            withLock(function () use ($m) {
                $data = readUsers();
                unset($data['sessions'][$m[1]]);
                writeUsers($data);
            });
        }
        respond(['ok' => true]);

    /* ---------- 文档列表（公开） ---------- */
    case 'list':
        $index = readIndex();
        $pages = [];
        foreach ($index['pages'] as $id => $meta) {
            if (!is_file(pagePath((string) $id)) || !is_array($meta)) {
                continue;
            }
            $pages[] = array_merge(['id' => $id], $meta);
        }
        // 按 group 固定顺序 + order + title 排
        $groupOrder = ['开始使用' => 0, 'API 参考' => 1, '控制台' => 2, '其他' => 3];
        usort($pages, static function ($a, $b) use ($groupOrder) {
            $ga = $groupOrder[$a['group'] ?? ''] ?? 99;
            $gb = $groupOrder[$b['group'] ?? ''] ?? 99;
            if ($ga !== $gb) {
                return $ga <=> $gb;
            }
            $oa = (int) ($a['order'] ?? 0);
            $ob = (int) ($b['order'] ?? 0);
            if ($oa !== $ob) {
                return $oa <=> $ob;
            }
            return strcmp($a['id'], $b['id']);
        });
        respond(['ok' => true, 'pages' => $pages]);

    /* ---------- 读取一篇（公开） ---------- */
    case 'get':
        $id = cleanId((string) ($_GET['page'] ?? ''));
        $path = pagePath($id);
        $index = readIndex();
        $version = (string) ($_GET['version'] ?? '');

        if ($version !== '') {
            if (!preg_match('/^' . preg_quote($id, '/') . '\.\d{8}-\d{6}\.[0-9a-f]{6}\.md$/', $version)) {
                fail(400, '历史版本文件名不合法');
            }
            $vp = HISTORY_DIR . '/' . $version;
            if (!is_file($vp)) {
                fail(404, '该历史版本不存在');
            }
            $content = @file_get_contents($vp);
        } else {
            if (!is_file($path)) {
                fail(404, '文档不存在');
            }
            $content = @file_get_contents($path);
        }
        if ($content === false) {
            fail(500, '无法读取文档内容');
        }
        $meta = $index['pages'][$id] ?? parseFrontmatter($content);
        respond([
            'ok' => true, 'page' => $id, 'content' => $content,
            'meta' => $meta, 'version' => $version,
        ]);

    /* ---------- 历史版本列表（公开） ---------- */
    case 'history':
        $id = cleanId((string) ($_GET['page'] ?? ''));
        // glob 不支持 preg_quote 的反斜杠转义；id 已限定 [A-Za-z0-9_-]，直接用安全
    $files = glob(HISTORY_DIR . '/' . $id . '.*.md') ?: [];
        usort($files, static fn($a, $b) => filemtime($b) <=> filemtime($a));
        $versions = [];
        foreach ($files as $file) {
            $versions[] = [
                'name' => basename($file),
                'time' => gmdate('Y-m-d\TH:i:s\Z', filemtime($file)),
                'size' => filesize($file),
            ];
        }
        respond(['ok' => true, 'versions' => $versions]);

    /* ---------- 搜索（公开） ---------- */
    case 'search':
        $q = trim((string) ($_GET['q'] ?? ''));
        if ($q === '') {
            respond(['ok' => true, 'results' => []]);
        }
        $index = readIndex();
        $needle = function_exists('mb_strtolower') ? mb_strtolower($q, 'UTF-8') : strtolower($q);
        $results = [];
        foreach ($index['pages'] as $id => $meta) {
            $path = pagePath((string) $id);
            if (!is_file($path) || !is_array($meta)) {
                continue;
            }
            $content = (string) @file_get_contents($path);
            $body = preg_replace('/^---\r?\n.*?\r?\n---\r?\n?/s', '', $content) ?? $content;
            $haystack = ($meta['title'] ?? '') . ' ' . ($meta['group'] ?? '') . ' '
                . implode(' ', $meta['tags'] ?? []) . ' ' . $id . ' ' . $body;
            $haystack = function_exists('mb_strtolower')
                ? mb_strtolower($haystack, 'UTF-8') : strtolower($haystack);
            if (strpos($haystack, $needle) !== false) {
                $results[] = [
                    'id' => $id, 'title' => $meta['title'] ?? $id,
                    'group' => $meta['group'] ?? '', 'tags' => $meta['tags'] ?? [],
                    'snippet' => makeSnippet($body, $q),
                ];
                if (count($results) >= 50) {
                    break;
                }
            }
        }
        respond(['ok' => true, 'results' => $results]);

    /* ---------- 保存 / 新增（仅管理员） ---------- */
    case 'save':
        requirePost();
        $user = requireAdmin();
        $body = requestBody();
        $id = cleanId((string) ($body['page'] ?? ''));
        $content = (string) ($body['content'] ?? '');
        if (strlen($content) > 2 * 1024 * 1024) {
            fail(413, '文档内容不能超过 2 MB');
        }
        $content = rtrim($content, "\r\n") . "\n";
        $parsed = parseFrontmatter($content);
        $title = trim((string) ($body['title'] ?? ''));
        if ($title === '') {
            $title = $parsed['title'] !== '' ? $parsed['title'] : $id;
        }
        $group = trim((string) ($body['group'] ?? ''));
        if ($group === '') {
            $group = $parsed['group'] !== '' ? $parsed['group'] : '其他';
        }
        $tags = $body['tags'] ?? $parsed['tags'];
        if (is_string($tags)) {
            $tags = array_values(array_filter(array_map('trim', explode(',', $tags)), static fn($t) => $t !== ''));
        }
        if (!is_array($tags)) {
            $tags = $parsed['tags'];
        }
        $stamp = now();

        // 规范化 frontmatter，保证与索引一致
        $fm = "---\ntitle: {$title}\ngroup: {$group}\n"
            . 'tags: [' . implode(',', $tags) . "]\n---\n\n";
        $bodyOnly = preg_replace('/^---\r?\n.*?\r?\n---\r?\n?/s', '', $content) ?? $content;
        $content = $fm . ltrim($bodyOnly, "\r\n");

        $meta = withLock(function () use ($id, $content, $title, $group, $tags, $stamp, $user) {
            $path = pagePath($id);
            if (is_file($path)) {
                $old = @file_get_contents($path);
                if ($old !== false) {
                    ensureDir(HISTORY_DIR);
                    $backup = HISTORY_DIR . '/' . $id . '.' . date('Ymd-His') . '.'
                        . bin2hex(random_bytes(3)) . '.md';
                    @file_put_contents($backup, $old, LOCK_EX);
                    pruneHistory($id);
                }
            }
            $tmp = $path . '.tmp.' . bin2hex(random_bytes(6));
            if (@file_put_contents($tmp, $content, LOCK_EX) === false || !@rename($tmp, $path)) {
                @unlink($tmp);
                fail(500, '无法保存文档');
            }
            $index = readIndex();
            $prev = $index['pages'][$id] ?? [];
            $meta = [
                'title' => $title, 'group' => $group, 'tags' => $tags,
                'author' => $prev['author'] ?? $user['username'],
                'created' => $prev['created'] ?? $stamp,
                'modified' => $stamp,
            ];
            $index['pages'][$id] = $meta;
            writeIndex($index);
            return $meta;
        });
        respond(['ok' => true, 'page' => $id, 'meta' => $meta]);

    /* ---------- 删除（仅管理员） ---------- */
    case 'delete':
        requirePost();
        requireAdmin();
        $body = requestBody();
        $id = cleanId((string) ($body['page'] ?? ''));
        $path = pagePath($id);
        if (!is_file($path)) {
            fail(404, '文档不存在或已被删除');
        }
        withLock(function () use ($id, $path) {
            $index = readIndex();
            unset($index['pages'][$id]);
            writeIndex($index);
            @unlink($path);
            foreach (glob(HISTORY_DIR . '/' . preg_quote($id, '/') . '.*.md') ?: [] as $file) {
                @unlink($file);
            }
        });
        respond(['ok' => true, 'page' => $id]);

    default:
        fail(400, '未知的 action');
}
