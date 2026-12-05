<?php
/**
 * SinAI CE 文档系统
 * 单文件 PHP · 外部 JSON 配置与内容 · 支持 Markdown · 带后台管理
 *
 * 与原版的差异：原本硬编码在 PHP 里的站点参数和默认章节，全部移到外部 JSON：
 *   data/config.json         站点名称、版本、标语、分页、默认标签、初始管理员账号
 *   data/default_docs.json    首次启动写入的默认章节
 * 文件缺失时会自动退回内置默认值，所以把这两个 JSON 删掉系统依然能跑。
 *
 * 运行时数据仍写在 data/ 下：admin.json / tags.json / docs.json / revisions.json
 */

const DATA_DIR = __DIR__ . '/data';

/**
 * 读取外部 JSON。缺失、空文件或非法 JSON 都退回默认值。
 */
function load_external_json(string $path, array $fallback): array
{
    if (!is_file($path)) {
        return $fallback;
    }
    $raw = @file_get_contents($path);
    if ($raw === false || trim($raw) === '') {
        return $fallback;
    }
    $data = json_decode($raw, true);
    return is_array($data) ? $data : $fallback;
}

/* ── 配置：全部来自 data/config.json ── */

$CFG = load_external_json(DATA_DIR . '/config.json', [
    'appName'          => 'SinAI CE',
    'appVersion'       => '0.2.0',
    'siteTagline'      => '纯 NumPy 手写神经网络 · 从 103K 到 72B · 社区驱动',
    'perPage'          => 20,
    'maxRevisions'     => 40,
    'defaultTags'      => ['NumPy', 'Transformer', '手写', '教程', '架构', '社区', 'Python'],
    'adminUser'        => 'admin',
    'adminInitialPass' => 'sinai2026',
]);

define('APP_NAME',      (string)($CFG['appName'] ?? 'SinAI CE'));
define('APP_VERSION',   (string)($CFG['appVersion'] ?? '0.2.0'));
define('SITE_TAGLINE',  (string)($CFG['siteTagline'] ?? ''));
define('PER_PAGE',      max(1, (int)($CFG['perPage'] ?? 20)));
define('MAX_REVISIONS', max(1, (int)($CFG['maxRevisions'] ?? 40)));
define('ADMIN_USER',    (string)($CFG['adminUser'] ?? 'admin'));
define('ADMIN_PASS',    (string)($CFG['adminInitialPass'] ?? 'sinai2026'));
define('DEFAULT_TAGS',  array_values(array_filter(
    array_map('strval', (array)($CFG['defaultTags'] ?? [])),
    static fn($t) => $t !== ''
)));

if (!headers_sent()) {
    error_reporting(E_ALL);
    ini_set('display_errors', '0');
    ini_set('log_errors', '1');
}

/* ══════════════════════════════════════════════════════
   1. 数据层
   ══════════════════════════════════════════════════════ */

function put_atomic(string $file, string $content): bool
{
    $tmp = $file . '.' . getmypid() . '.tmp';
    if (@file_put_contents($tmp, $content, LOCK_EX) === false) {
        return false;
    }
    if (!@rename($tmp, $file)) {
        @unlink($tmp);
        return false;
    }
    return true;
}

function db_read(string $name, $default = [])
{
    $file = DATA_DIR . '/' . $name;
    if (!is_file($file)) {
        return $default;
    }
    $raw = @file_get_contents($file);
    if ($raw === false || trim($raw) === '') {
        return $default;
    }
    $data = json_decode($raw, true);
    return is_array($data) ? $data : $default;
}

function db_write(string $name, array $data): bool
{
    if (!is_dir(DATA_DIR)) {
        @mkdir(DATA_DIR, 0775, true);
    }
    $json = json_encode(
        $data,
        JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES | JSON_PRETTY_PRINT
    );
    return put_atomic(DATA_DIR . '/' . $name, $json);
}

/**
 * 默认章节：来自 data/default_docs.json。
 * 兼容两种写法：{"nodes": [...]} 或直接 [...]。
 */
function get_default_docs(): array
{
    $data = load_external_json(DATA_DIR . '/default_docs.json', []);
    $nodes = isset($data['nodes']) && is_array($data['nodes']) ? $data['nodes'] : $data;
    return array_values($nodes);
}

function bootstrap_state()
{
    if (!is_dir(DATA_DIR)) {
        @mkdir(DATA_DIR, 0775, true);
    }

    if (!is_file(DATA_DIR . '/admin.json')) {
        db_write('admin.json', [
            'username'  => ADMIN_USER,
            'password'  => password_hash(ADMIN_PASS, PASSWORD_DEFAULT),
            'createdAt' => now(),
        ]);
    }

    if (!is_file(DATA_DIR . '/tags.json')) {
        db_write('tags.json', DEFAULT_TAGS);
    }

    if (!is_file(DATA_DIR . '/docs.json')) {
        db_write('docs.json', [
            'nodes' => get_default_docs(),
            'updatedAt' => now()
        ]);
    }

    if (!is_file(DATA_DIR . '/revisions.json')) {
        db_write('revisions.json', []);
    }

    $ht = DATA_DIR . '/.htaccess';
    if (is_dir(DATA_DIR) && !is_file($ht) && substr($_SERVER['SERVER_SOFTWARE'] ?? '', 0, 3) === 'Apa') {
        @file_put_contents($ht, "Require all denied\n<IfModule !mod_authz_core.c>\nDeny from all\n</IfModule>\n");
    }
}

/* ── 账号 ── */

function admin_load(): array
{
    static $cache = null;
    if ($cache === null) {
        $cache = db_read('admin.json', []);
    }
    return $cache;
}

function admin_verify(string $user, string $pass): bool
{
    $a = admin_load();
    if (!isset($a['username'], $a['password'])) {
        return false;
    }
    return strcasecmp((string)$a['username'], $user) === 0
        && password_verify($pass, (string)$a['password']);
}

function admin_update_password(string $newPass): bool
{
    $a = admin_load();
    $a['password'] = password_hash($newPass, PASSWORD_DEFAULT);
    $a['updatedAt'] = now();
    return db_write('admin.json', $a);
}

/* ── 章节 ── */

function doc_nodes(): array
{
    static $cache = null;
    if ($cache === null) {
        $data = db_read('docs.json', ['nodes' => []]);
        $nodes = isset($data['nodes']) && is_array($data['nodes']) ? $data['nodes'] : [];
        $cache = normalize_nodes($nodes);
    }
    return $cache;
}

function normalize_nodes(array $nodes): array
{
    $out = [];
    $ids = [];
    foreach ($nodes as $n) {
        if (!is_array($n) || !isset($n['id'])) {
            continue;
        }
        $id = (string)$n['id'];
        if (isset($ids[$id])) {
            continue;
        }
        $ids[$id] = true;
        $out[$id] = [
            'id'        => $id,
            'title'     => (string)($n['title'] ?? '未命名'),
            'desc'      => (string)($n['desc'] ?? ''),
            'content'   => (string)($n['content'] ?? ''),
            'parent'    => isset($n['parent']) && $n['parent'] !== null && $n['parent'] !== ''
                            ? (string)$n['parent'] : null,
            'order'     => (int)($n['order'] ?? 0),
            'tags'      => array_values(array_unique(array_filter(
                                array_map('strval', (array)($n['tags'] ?? [])),
                                static fn($t) => $t !== ''
                            ))),
            'createdAt' => (string)($n['createdAt'] ?? now()),
            'updatedAt' => (string)($n['updatedAt'] ?? now()),
        ];
    }
    return $out;
}

function doc_save_nodes(array $map): bool
{
    $nodes = array_values($map);
    usort($nodes, static fn($a, $b) => $a['order'] <=> $b['order']);
    return db_write('docs.json', ['nodes' => $nodes, 'updatedAt' => now()]);
}

function doc_get(string $id): ?array
{
    $all = doc_nodes();
    return $all[$id] ?? null;
}

function doc_children(?string $parentId): array
{
    $out = [];
    foreach (doc_nodes() as $id => $n) {
        if ($n['parent'] === $parentId) {
            $out[] = $n;
        }
    }
    usort($out, static function ($a, $b) {
        return [$a['order'], $a['createdAt']] <=> [$b['order'], $b['createdAt']];
    });
    return $out;
}

function doc_trail(string $id): array
{
    $all = doc_nodes();
    $trail = [];
    $cur = $all[$id] ?? null;
    $guard = 0;
    while ($cur && $guard++ < 50) {
        array_unshift($trail, $cur);
        $cur = $cur['parent'] !== null ? ($all[$cur['parent']] ?? null) : null;
    }
    return $trail;
}

function doc_flat_order(): array
{
    $out = [];
    $walk = static function ($parent) use (&$walk, &$out) {
        foreach (doc_children($parent) as $child) {
            $out[] = $child['id'];
            $walk($child['id']);
        }
    };
    $walk(null);
    return $out;
}

function doc_subtree(string $id): array
{
    $out = [];
    $stack = [$id];
    $guard = 0;
    while ($stack && $guard++ < 10000) {
        $cur = array_pop($stack);
        $out[] = $cur;
        foreach (doc_children($cur) as $child) {
            $stack[] = $child['id'];
        }
    }
    return $out;
}

function doc_total(): int
{
    return count(doc_nodes());
}

/* ── 修订历史 ── */

function revisions_all(): array
{
    return db_read('revisions.json', []);
}

function revision_push(string $docId, array $snapshot, string $note): void
{
    $all = revisions_all();
    if (!isset($all[$docId]) || !is_array($all[$docId])) {
        $all[$docId] = [];
    }
    $rev = count($all[$docId]) + 1;
    array_unshift($all[$docId], [
        'rev'      => $rev,
        'time'     => now(),
        'note'     => $note,
        'title'    => $snapshot['title']   ?? '',
        'desc'     => $snapshot['desc']    ?? '',
        'content'  => $snapshot['content'] ?? '',
        'tags'     => $snapshot['tags']    ?? [],
    ]);
    if (count($all[$docId]) > MAX_REVISIONS) {
        $all[$docId] = array_slice($all[$docId], 0, MAX_REVISIONS);
    }
    db_write('revisions.json', $all);
}

function revision_list(string $docId): array
{
    $all = revisions_all();
    return isset($all[$docId]) && is_array($all[$docId]) ? $all[$docId] : [];
}

function revision_get(string $docId, int $rev): ?array
{
    foreach (revision_list($docId) as $r) {
        if ((int)$r['rev'] === $rev) {
            return $r;
        }
    }
    return null;
}

/* ── 标签 ── */

function tags_all(): array
{
    $raw = db_read('tags.json', DEFAULT_TAGS);
    if (!is_array($raw)) {
        return DEFAULT_TAGS;
    }
    $list = array_values(array_filter(array_map('strval', $raw), static fn($t) => $t !== ''));
    return array_values(array_unique($list));
}

function tags_save(array $list): bool
{
    return db_write('tags.json', array_values(array_unique(array_filter(
        array_map('trim', array_map('strval', $list)),
        static fn($t) => $t !== ''
    ))));
}

function tags_counts(): array
{
    $counts = [];
    foreach (doc_nodes() as $n) {
        foreach ($n['tags'] as $t) {
            $counts[$t] = ($counts[$t] ?? 0) + 1;
        }
    }
    return $counts;
}

/* ══════════════════════════════════════════════════════
   2. 安全工具
   ══════════════════════════════════════════════════════ */

function e($s): string
{
    return htmlspecialchars((string)$s, ENT_QUOTES | ENT_SUBSTITUTE, 'UTF-8');
}

if (!function_exists('mb_stripos')) {
    function mb_stripos($haystack, $needle, int $offset = 0, $encoding = null)
    {
        return stripos((string)$haystack, (string)$needle, $offset);
    }
}
if (!function_exists('mb_substr')) {
    function mb_substr($string, int $start, ?int $length = null, $encoding = null)
    {
        return $length === null ? substr($string, $start) : substr($string, $start, $length);
    }
}
if (!function_exists('mb_strlen')) {
    function mb_strlen($string, $encoding = null)
    {
        return strlen((string)$string);
    }
}

function now(): string
{
    return date('Y-m-d H:i:s');
}

function csrf_token(): string
{
    if (empty($_SESSION['csrf'])) {
        $_SESSION['csrf'] = bin2hex(random_bytes(16));
    }
    return $_SESSION['csrf'];
}

function csrf_field(): string
{
    return '<input type="hidden" name="_csrf" value="' . e(csrf_token()) . '">';
}

function csrf_valid(?string $token): bool
{
    return !empty($_SESSION['csrf']) && is_string($token)
        && hash_equals($_SESSION['csrf'], $token);
}

function is_login(): bool
{
    return !empty($_SESSION['login']);
}

function require_login(): void
{
    if (!is_login()) {
        header('Location: index.php?r=admin/login');
        exit;
    }
}

function require_post(): void
{
    if (($_SERVER['REQUEST_METHOD'] ?? 'GET') !== 'POST') {
        http_response_code(405);
        exit('405 Method Not Allowed');
    }
    if (!csrf_valid($_POST['_csrf'] ?? null)) {
        http_response_code(400);
        exit('400 CSRF 校验失败，请返回重试');
    }
}

function param(string $key, string $default = ''): string
{
    $v = $_GET[$key] ?? $_POST[$key] ?? $default;
    return is_scalar($v) ? trim((string)$v) : $default;
}

function safe_url(string $url): string
{
    $u = trim($url);
    if ($u === '') {
        return '#';
    }
    if (preg_match('#^(https?://|mailto:)#i', $u)) {
        return $u;
    }
    if (strncmp($u, '/', 1) === 0 && strncmp($u, '//', 2) !== 0) {
        return $u;
    }
    if (preg_match('#^[A-Za-z0-9_\-./]+\.(md|markdown|html?|png|jpe?g|gif|svg|webp)$#', $u)) {
        return $u;
    }
    if (preg_match('~^#[A-Za-z0-9_\-]+$~', $u)) {
        return $u;
    }
    return '#';
}

function strip_markdown(string $md): string
{
    $t = preg_replace('/```.*?```/s', ' ', $md);
    $t = preg_replace('/`[^`]*`/', ' ', $t);
    $t = preg_replace('/!?\[([^\]]*)\]\([^)]*\)/', '$1', $t);
    $t = preg_replace('/[#>*_~\-]+/', ' ', $t);
    return trim(preg_replace('/\s+/u', ' ', $t) ?? '');
}

function excerpt_around(string $text, string $kw, int $len = 120): string
{
    $pos = mb_stripos($text, $kw, 0, 'UTF-8');
    if ($pos === false) {
        return mb_substr($text, 0, $len, 'UTF-8') . (mb_strlen($text, 'UTF-8') > $len ? '…' : '');
    }
    $start = max(0, $pos - intdiv($len, 3));
    $out = mb_substr($text, $start, $len, 'UTF-8');
    return ($start > 0 ? '…' : '') . $out . (mb_strlen($text, 'UTF-8') > $start + $len ? '…' : '');
}

function highlight_kw(string $text, string $kw): string
{
    if ($kw === '') {
        return e($text);
    }
    $safe = e($text);
    return preg_replace(
        '/(' . preg_quote(e($kw), '/') . ')/iu',
        '<mark>$1</mark>',
        $safe
    );
}

/* ══════════════════════════════════════════════════════
   3. Markdown 渲染
   ══════════════════════════════════════════════════════ */

function md_render(string $md, bool $hl = true): string
{
    $md   = str_replace(["\r\n", "\r"], "\n", $md);
    $md   = str_replace("\t", '    ', $md);
    $lines = explode("\n", $md);
    $n     = count($lines);
    $out   = [];
    $i     = 0;

    while ($i < $n) {
        $line = $lines[$i];
        $trim = trim($line);

        if ($trim === '') {
            $i++;
            continue;
        }

        if (preg_match('/^```+\s*([A-Za-z0-9_+-]*)\s*$/', $trim, $m)) {
            $lang = strtolower($m[1]);
            $i++;
            $code = [];
            while ($i < $n && !preg_match('/^```+\s*$/', trim($lines[$i]))) {
                $code[] = $lines[$i];
                $i++;
            }
            $i++;
            $raw   = implode("\n", $code);
            $inner = $hl && $lang !== '' ? hl_code($lang, $raw) : e($raw);
            $cls   = $lang !== '' ? ' class="lang-' . e($lang) . '"' : '';
            $out[] = '<pre class="md-code"' . $cls . ' data-lang="' . e($lang) . '"><code>' . $inner . '</code></pre>';
            continue;
        }

        if (preg_match('/^(\*{3,}|-{3,}|_{3,})$/', $trim)) {
            $out[] = '<hr>';
            $i++;
            continue;
        }

        if (preg_match('/^(#{1,6})\s+(.*)$/', $trim, $m)) {
            $lv  = strlen($m[1]);
            $txt = md_inline(trim($m[2]));
            $out[] = "<h{$lv}>{$txt}</h{$lv}>";
            $i++;
            continue;
        }

        if (strpos($line, '|') !== false && isset($lines[$i + 1])
            && preg_match('/^\s*\|?[\s:|-]+\|[\s:|-]*$/', $lines[$i + 1])
            && strpos($lines[$i + 1], '-') !== false) {
            $head = md_table_row($line);
            $align = md_table_align($lines[$i + 1]);
            $i += 2;
            $body = [];
            while ($i < $n && trim($lines[$i]) !== '' && strpos($lines[$i], '|') !== false) {
                $body[] = md_table_row($lines[$i]);
                $i++;
            }
            $out[] = md_table_html($head, $align, $body);
            continue;
        }

        if (preg_match('/^>\s?(.*)$/', $trim, $m)) {
            $buf = [];
            while ($i < $n && preg_match('/^>\s?(.*)$/', trim($lines[$i]), $m)) {
                $buf[] = $m[1];
                $i++;
            }
            $out[] = '<blockquote>' . md_render(implode("\n", $buf), $hl) . '</blockquote>';
            continue;
        }

        if (preg_match('/^[*+-]\s+(.*)$/', $trim)) {
            $items = [];
            while ($i < $n && preg_match('/^\s*[*+-]\s+(.*)$/', $lines[$i], $m)) {
                $items[] = md_inline($m[1]);
                $i++;
            }
            $out[] = '<ul>' . implode('', array_map(static fn($t) => "<li>{$t}</li>", $items)) . '</ul>';
            continue;
        }

        if (preg_match('/^\d+[.)]\s+(.*)$/', $trim)) {
            $items = [];
            while ($i < $n && preg_match('/^\s*\d+[.)]\s+(.*)$/', $lines[$i], $m)) {
                $items[] = md_inline($m[1]);
                $i++;
            }
            $out[] = '<ol>' . implode('', array_map(static fn($t) => "<li>{$t}</li>", $items)) . '</ol>';
            continue;
        }

        $para = [];
        while ($i < $n && trim($lines[$i]) !== ''
               && !preg_match('/^#{1,6}\s/', trim($lines[$i]))
               && !preg_match('/^```/', trim($lines[$i]))
               && !preg_match('/^>/', trim($lines[$i]))
               && !preg_match('/^(\*{3,}|-{3,}|_{3,})$/', trim($lines[$i]))) {
            $para[] = trim($lines[$i]);
            $i++;
        }
        if ($para) {
            $out[] = '<p>' . md_inline(implode("\n", $para)) . '</p>';
        } else {
            $i++;
        }
    }

    return implode("\n", $out);
}

function md_table_row(string $line): array
{
    $line = trim($line);
    $line = preg_replace('/^\|/', '', $line);
    $line = preg_replace('/\|$/', '', $line);
    $cells = explode('|', $line);
    return array_map(static fn($c) => md_inline(trim($c)), $cells);
}

function md_table_align(string $sepLine): array
{
    $sepLine = trim($sepLine);
    $sepLine = preg_replace('/^\|/', '', $sepLine);
    $sepLine = preg_replace('/\|$/', '', $sepLine);
    $out = [];
    foreach (explode('|', $sepLine) as $c) {
        $c = trim($c);
        if (preg_match('/^:.*:$/', $c)) {
            $out[] = 'center';
        } elseif (substr($c, -1) === ':') {
            $out[] = 'right';
        } else {
            $out[] = '';
        }
    }
    return $out;
}

function md_table_html(array $head, array $align, array $body): string
{
    $th = '';
    foreach ($head as $k => $cell) {
        $th .= '<th' . (isset($align[$k]) && $align[$k] !== '' ? ' style="text-align:' . $align[$k] . '"' : '') . '>' . $cell . '</th>';
    }
    $rows = '';
    foreach ($body as $row) {
        $td = '';
        foreach ($row as $k => $cell) {
            $td .= '<td' . (isset($align[$k]) && $align[$k] !== '' ? ' style="text-align:' . $align[$k] . '"' : '') . '>' . $cell . '</td>';
        }
        $rows .= "<tr>{$td}</tr>";
    }
    return '<div class="table-wrap"><table><thead><tr>' . $th . '</tr></thead><tbody>' . $rows . '</tbody></table></div>';
}

function md_inline(string $s): string
{
    $slots = [];
    $keep  = static function ($html) use (&$slots) {
        $k = "\x01I" . count($slots) . "\x02";
        $slots[$k] = $html;
        return $k;
    };

    $s = preg_replace_callback('/`([^`]+)`/', static function ($m) use ($keep) {
        return $keep('<code>' . e($m[1]) . '</code>');
    }, $s);

    $s = e($s);

    $s = preg_replace_callback('/!\[([^\]]*)\]\(([^)\s]+)\)/', static function ($m) use ($keep) {
        $url = safe_url(html_entity_decode($m[2], ENT_QUOTES, 'UTF-8'));
        $alt = $m[1];
        return $keep('<img src="' . e($url) . '" alt="' . $alt . '" loading="lazy">');
    }, $s);

    $s = preg_replace_callback('/\[([^\]]+)\]\(([^)\s]+)\)/', static function ($m) use ($keep) {
        $url = safe_url(html_entity_decode($m[2], ENT_QUOTES, 'UTF-8'));
        $ext = preg_match('#^(https?://|mailto:)#i', $url) ? ' target="_blank" rel="noopener noreferrer"' : '';
        return $keep('<a href="' . e($url) . '"' . $ext . '>' . $m[1] . '</a>');
    }, $s);

    $s = preg_replace('/~~(.+?)~~/s', '<del>$1</del>', $s);
    $s = preg_replace('/==(.+?)==/s', '<mark>$1</mark>', $s);
    $s = preg_replace('/\*\*(?=\S)(.+?)(?<=\S)\*\*/s', '<strong>$1</strong>', $s);
    $s = preg_replace('/__(?=\S)(.+?)(?<=\S)__/s', '<strong>$1</strong>', $s);
    $s = preg_replace('/(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])/s', '<em>$1</em>', $s);
    $s = preg_replace('/(?<![\w_])_(?=\S)([^_\n]+?)(?<=\S)_(?![\w_])/s', '<em>$1</em>', $s);

    $s = preg_replace('/ {2,}\n/', "<br>\n", $s);
    $s = nl2br($s, false);

    return strtr($s, $slots);
}

function hl_define(string $lang): array
{
    static $defs = null;
    if ($defs === null) {
        $defs = [
            'php' => [
                'comment' => '/(\/\*.*?\*\/|\/\/[^\n]*|#[^\n]*)/s',
                'string'  => '/("(?:\\\\.|[^"\\\\])*"|\'(?:\\\\.|[^\'\\\\])*\')/s',
                'kw'      => 'abstract|and|array|as|break|callable|case|catch|class|clone|const|continue|declare|default|do|echo|else|elseif|empty|enddeclare|endfor|endforeach|endif|endswitch|endwhile|enum|extends|final|finally|fn|for|foreach|function|global|goto|if|implements|include|include_once|instanceof|insteadof|interface|isset|list|match|namespace|new|or|print|private|protected|public|readonly|require|require_once|return|static|switch|throw|trait|try|unset|use|var|while|xor|yield|true|false|null|int|string|bool|float|void|iterable|object|mixed|never|self|parent',
                'builtin' => 'echo|print_r|var_dump|array_map|array_filter|count|implode|explode|json_encode|json_decode|file_get_contents|file_put_contents|preg_match|preg_replace|str_replace|trim|substr|strlen|strpos|in_array|is_array|is_file|date|sprintf|printf',
            ],
            'js' => [
                'comment' => '/(\/\*.*?\*\/|\/\/[^\n]*)/s',
                'string'  => '/(`(?:\\\\.|[^`\\\\])*`|"(?:\\\\.|[^"\\\\])*"|\'(?:\\\\.|[^\'\\\\])*\')/s',
                'kw'      => 'async|await|break|case|catch|class|const|continue|debugger|default|delete|do|else|export|extends|finally|for|from|function|get|if|import|in|instanceof|let|new|of|return|set|static|super|switch|this|throw|try|typeof|var|void|while|with|yield|true|false|null|undefined',
                'builtin' => 'console|window|document|Math|JSON|Array|Object|String|Number|Boolean|Promise|Set|Map',
            ],
            'json' => [
                'comment' => '/(?!)/',
                'string'  => '/"(?:\\\\.|[^"\\\\])*"/s',
                'kw'      => 'true|false|null',
                'builtin' => '',
            ],
            'bash' => [
                'comment' => '/#[^\n]*/',
                'string'  => '/("(?:\\\\.|[^"\\\\])*"|\'[^\']*\')/s',
                'kw'      => 'if|then|else|elif|fi|for|while|do|done|case|esac|function|return|export|local|echo|cd|source|exit|set',
                'builtin' => 'grep|sed|awk|cat|ls|cp|mv|rm|mkdir|touch|chmod|curl|npm|node|php|git',
            ],
            'python' => [
                'comment' => '/#[^\n]*/',
                'string'  => '/("""[\s\S]*?"""|"(?:\\\\.|[^"\\\\])*"|\'(?:\\\\.|[^\'\\\\])*\')/s',
                'kw'      => 'and|as|assert|async|await|break|class|continue|def|del|elif|else|except|finally|for|from|global|if|import|in|is|lambda|None|nonlocal|not|or|pass|raise|return|True|False|try|while|with|yield',
                'builtin' => 'print|len|range|dict|list|set|tuple|str|int|float|open|self',
            ],
            'css' => [
                'comment' => '/\/\*.*?\*\//s',
                'string'  => '/("(?:\\\\.|[^"\\\\])*"|\'(?:\\\\.|[^\'\\\\])*\')/s',
                'kw'      => 'important|inherit|initial|unset|auto|none|flex|grid|block|inline',
                'builtin' => '',
            ],
            'sql' => [
                'comment' => '/(--[^\n]*|\/\*.*?\*\/)/s',
                'string'  => '/(\'(?:\\\\.|[^\'\\\\])*\'|"(?:\\\\.|[^"\\\\])*")/s',
                'kw'      => 'SELECT|FROM|WHERE|INSERT|INTO|VALUES|UPDATE|SET|DELETE|CREATE|TABLE|ALTER|DROP|INDEX|ORDER|BY|GROUP|LIMIT|JOIN|LEFT|RIGHT|INNER|OUTER|ON|AS|AND|OR|NOT|NULL|IS|IN|BETWEEN|LIKE|DISTINCT|COUNT|SUM|AVG|MIN|MAX',
                'builtin' => '',
            ],
        ];
    }
    $lang = strtolower($lang);
    if (isset($defs[$lang])) {
        return $defs[$lang];
    }
    return [
        'comment' => '/(\/\/[^\n]*|#[^\n]*|\/\*[\s\S]*?\*\/)/',
        'string'  => '/("(?:\\\\.|[^"\\\\])*"|\'(?:\\\\.|[^\'\\\\])*\')/s',
        'kw'      => '',
        'builtin' => '',
    ];
}

function hl_code(string $lang, string $code): string
{
    $def = hl_define($lang);

    $slots = [];
    $keep = static function ($cls, $text) use (&$slots) {
        $k = "\x01C" . count($slots) . "\x02";
        $slots[$k] = '<span class="tk-' . $cls . '">' . e($text) . '</span>';
        return $k;
    };

    $code = preg_replace_callback($def['string'], static fn($m) => $keep('str', $m[0]), $code);
    $code = preg_replace_callback($def['comment'], static fn($m) => $keep('com', $m[0]), $code);
    $code = preg_replace_callback('/\b\d+(?:\.\d+)?\b/', static fn($m) => $keep('num', $m[0]), $code);
    if ($def['kw'] !== '') {
        $kw = '(?:' . $def['kw'] . ')';
        $code = preg_replace_callback('/\b' . $kw . '\b/i', static fn($m) => $keep('kw', $m[0]), $code);
    }
    if ($def['builtin'] !== '') {
        $bi = '(?:' . $def['builtin'] . ')';
        $code = preg_replace_callback('/\b' . $bi . '\b/i', static fn($m) => $keep('bi', $m[0]), $code);
    }
    $code = preg_replace_callback('/\b([A-Za-z_]\w*)(?=\s*\()/', static fn($m) => $keep('fn', $m[0]), $code);

    $code = e($code);
    return strtr($code, $slots);
}

/* ══════════════════════════════════════════════════════
   4. 会话、提示与写操作
   ══════════════════════════════════════════════════════ */

if (session_status() === PHP_SESSION_NONE) {
    session_name('SINAIDOCS');
    session_start([
        'cookie_httponly' => true,
        'cookie_samesite' => 'Lax',
    ]);
}

bootstrap_state();

function flash(string $type, string $text): void
{
    $_SESSION['flash'] = ['type' => $type, 'text' => $text];
}

function take_flash(): ?array
{
    if (empty($_SESSION['flash'])) {
        return null;
    }
    $f = $_SESSION['flash'];
    unset($_SESSION['flash']);
    return is_array($f) ? $f : null;
}

function redirect_to(string $url): void
{
    header('Location: ' . $url);
    exit;
}

function new_id(array $map): string
{
    do {
        $id = sprintf('%d%03d', time(), random_int(0, 999));
    } while (isset($map[$id]));
    return $id;
}

function valid_parent(string $parent, array $map, ?string $selfId = null): bool
{
    if ($parent === '') {
        return true;
    }
    if (!isset($map[$parent])) {
        return false;
    }
    if ($selfId !== null && ($parent === $selfId || in_array($parent, doc_subtree($selfId), true))) {
        return false;
    }
    return true;
}

function next_order(array $map, ?string $parentId): int
{
    $max = 0;
    foreach ($map as $n) {
        if ($n['parent'] === $parentId && $n['order'] > $max) {
            $max = $n['order'];
        }
    }
    return $max + 1;
}

function read_tags_input(): array
{
    $raw = $_POST['tags'] ?? [];
    if (is_string($raw)) {
        $raw = preg_split('/[,，]/u', $raw) ?: [];
    }
    if (!is_array($raw)) {
        return [];
    }
    return array_values(array_unique(array_filter(array_map('trim', array_map('strval', $raw)), static fn($t) => $t !== '')));
}

function search_docs(string $q): array
{
    $q = trim($q);
    if ($q === '') {
        return [];
    }
    $hits = [];
    foreach (doc_nodes() as $id => $nd) {
        $score = 0;
        $where = [];
        if (mb_stripos($nd['title'], $q, 0, 'UTF-8') !== false) { $score += 10; $where[] = 'title'; }
        foreach ($nd['tags'] as $t) {
            if (mb_stripos($t, $q, 0, 'UTF-8') !== false) { $score += 8; $where[] = 'tag'; break; }
        }
        if (mb_stripos($nd['desc'], $q, 0, 'UTF-8') !== false)   { $score += 5; $where[] = 'desc'; }
        if (mb_stripos(strip_markdown($nd['content']), $q, 0, 'UTF-8') !== false) { $score += 2; $where[] = 'body'; }

        if ($score > 0) {
            $hits[] = [
                'node'  => $nd,
                'score' => $score,
                'where' => $where,
                'plain' => strip_markdown($nd['content']),
            ];
        }
    }
    usort($hits, static function ($a, $b) {
        return [$b['score'], $b['node']['updatedAt']] <=> [$a['score'], $a['node']['updatedAt']];
    });
    return $hits;
}

/* ══════════════════════════════════════════════════════
   5. 写操作
   ══════════════════════════════════════════════════════ */

$act = isset($_POST['act']) ? (string)$_POST['act'] : '';

if ($act === 'login') {
    require_post();
    if (admin_verify((string)($_POST['user'] ?? ''), (string)($_POST['pass'] ?? ''))) {
        session_regenerate_id(true);
        $_SESSION['login'] = true;
        flash('ok', '登录成功，欢迎回来');
        redirect_to('index.php?r=admin');
    }
    flash('err', '账号或密码错误');
    redirect_to('index.php?r=admin/login');
}

if ($act === 'logout') {
    require_post();
    $_SESSION = [];
    if (ini_get('session.use_cookies')) {
        $p = session_get_cookie_params();
        setcookie(session_name(), '', time() - 42000, $p['path'], $p['domain'], $p['secure'], $p['httponly']);
    }
    session_destroy();
    redirect_to('index.php');
}

if ($act === 'password') {
    require_post();
    require_login();
    $old = (string)($_POST['old'] ?? '');
    $new = (string)($_POST['new'] ?? '');
    if (!admin_verify((string)(admin_load()['username'] ?? ''), $old)) {
        flash('err', '当前密码不正确');
    } elseif (strlen($new) < 6) {
        flash('err', '新密码至少 6 位');
    } elseif (admin_update_password($new)) {
        flash('ok', '密码已更新');
    } else {
        flash('err', '保存失败，请检查 data 目录是否可写');
    }
    redirect_to('index.php?r=admin/account');
}

if ($act === 'save') {
    require_post();
    require_login();

    $map  = doc_nodes();
    $id   = param('id');
    $isNew = ($id === '' || !isset($map[$id]));
    $title = param('title');
    $desc  = param('desc');
    $content = (string)($_POST['content'] ?? '');
    $parent = param('parent');
    $tags   = read_tags_input();

    if ($title === '') {
        flash('err', '标题不能为空');
        redirect_to('index.php?r=admin/edit' . ($isNew ? '&new=1' : '&id=' . urlencode($id)));
    }
    if (!valid_parent($parent, $map, $isNew ? null : $id)) {
        flash('err', '父级章节不合法');
        redirect_to('index.php?r=admin/edit' . ($isNew ? '&new=1' : '&id=' . urlencode($id)));
    }

    if ($isNew) {
        $id = new_id($map);
        $map[$id] = [
            'id' => $id, 'title' => $title, 'desc' => $desc, 'content' => $content,
            'parent' => $parent !== '' ? $parent : null, 'order' => next_order($map, $parent !== '' ? $parent : null),
            'tags' => $tags, 'createdAt' => now(), 'updatedAt' => now(),
        ];
        $lib = tags_all();
        $merged = array_values(array_unique(array_merge($lib, $tags)));
        if ($merged !== $lib) {
            tags_save($merged);
        }
        doc_save_nodes($map);
        flash('ok', '章节已创建');
    } else {
        revision_push($id, $map[$id], '修改前自动存档');
        $map[$id]['title']     = $title;
        $map[$id]['desc']      = $desc;
        $map[$id]['content']   = $content;
        $map[$id]['parent']    = $parent !== '' ? $parent : null;
        $map[$id]['tags']      = $tags;
        $map[$id]['updatedAt'] = now();
        doc_save_nodes($map);
        flash('ok', '已保存，同时自动存了一个修订版本');
    }
    redirect_to('index.php?r=doc&id=' . urlencode($id));
}

if ($act === 'delete') {
    require_post();
    require_login();

    $map = doc_nodes();
    $id  = param('id');
    if (!isset($map[$id])) {
        flash('err', '章节不存在');
        redirect_to('index.php?r=admin');
    }
    $sub = doc_subtree($id);
    foreach ($sub as $sid) {
        unset($map[$sid]);
    }
    doc_save_nodes($map);
    flash('ok', '已删除章节及其 ' . (count($sub) - 1) . ' 个子章节');
    redirect_to('index.php?r=admin');
}

if ($act === 'move') {
    require_post();
    require_login();

    $map = doc_nodes();
    $id  = param('id');
    $dir = param('dir');
    if (!isset($map[$id])) {
        redirect_to('index.php?r=admin');
    }

    if ($dir === 'up' || $dir === 'down') {
        $sibs = doc_children($map[$id]['parent']);
        $idx  = 0;
        foreach ($sibs as $k => $s) {
            if ($s['id'] === $id) { $idx = $k; break; }
        }
        $swap = $dir === 'up' ? $idx - 1 : $idx + 1;
        if ($swap >= 0 && $swap < count($sibs)) {
            $a = $map[$sibs[$idx]['id']];
            $b = $map[$sibs[$swap]['id']];
            if ($a['order'] === $b['order']) {
                $map[$a['id']]['order'] = $swap + 1;
                $map[$b['id']]['order'] = $idx + 1;
            } else {
                $map[$a['id']]['order'] = $b['order'];
                $map[$b['id']]['order'] = $a['order'];
            }
            doc_save_nodes($map);
        }
    } elseif ($dir === 'out') {
        $p = $map[$id]['parent'] !== null ? ($map[$map[$id]['parent']]['parent'] ?? null) : null;
        $map[$id]['parent'] = $p;
        $map[$id]['order']  = next_order($map, $p);
        doc_save_nodes($map);
    } elseif ($dir === 'into') {
        $target = param('target');
        if ($target !== '' && valid_parent($target, $map, $id)) {
            $map[$id]['parent'] = $target;
            $map[$id]['order']  = next_order($map, $target);
            doc_save_nodes($map);
        } else {
            flash('err', '目标位置不合法');
        }
    }
    redirect_to('index.php?r=admin');
}

if ($act === 'restore') {
    require_post();
    require_login();

    $map = doc_nodes();
    $id  = param('id');
    $rev = (int)param('rev');
    $r   = revision_get($id, $rev);
    if (!$r || !isset($map[$id])) {
        flash('err', '修订版本不存在');
    } else {
        revision_push($id, $map[$id], '回滚前自动存档');
        $map[$id]['title']     = (string)($r['title'] ?? '');
        $map[$id]['desc']      = (string)($r['desc'] ?? '');
        $map[$id]['content']   = (string)($r['content'] ?? '');
        $map[$id]['tags']      = (array)($r['tags'] ?? []);
        $map[$id]['updatedAt'] = now();
        doc_save_nodes($map);
        flash('ok', '已回滚到修订 #' . $rev);
    }
    redirect_to('index.php?r=admin/revisions&id=' . urlencode($id));
}

if ($act === 'tags') {
    require_post();
    require_login();
    $input = (string)($_POST['taglib'] ?? '');
    $list  = preg_split('/[,，\n]/u', $input) ?: [];
    if (tags_save($list)) {
        flash('ok', '标签库已更新');
    } else {
        flash('err', '标签库保存失败');
    }
    redirect_to('index.php?r=admin/tags');
}

/* ══════════════════════════════════════════════════════
   6. 视图辅助
   ══════════════════════════════════════════════════════ */

function render_tree_html(?string $parent, string $activeId, int $depth = 0): string
{
    $kids = doc_children($parent);
    if (!$kids) {
        return '';
    }
    $html = '<ul class="tree' . ($depth === 0 ? ' root' : '') . '">';
    foreach ($kids as $n) {
        $hasKids = (bool)doc_children($n['id']);
        $cur     = $n['id'] === $activeId ? ' class="cur"' : '';
        $html .= '<li' . $cur . '>';
        $html .= '<div class="tree-row">';
        if ($hasKids) {
            $html .= '<span class="caret" aria-hidden="true"></span>';
        } else {
            $html .= '<span class="caret leaf" aria-hidden="true"></span>';
        }
        $html .= '<a href="index.php?r=doc&id=' . urlencode($n['id']) . '">' . e($n['title']) . '</a>';
        $html .= '</div>';
        if ($hasKids) {
            $html .= render_tree_html($n['id'], $activeId, $depth + 1);
        }
        $html .= '</li>';
    }
    return $html . '</ul>';
}

function trail_html(array $trail): string
{
    if (!$trail) {
        return '';
    }
    $parts = [];
    foreach ($trail as $k => $n) {
        $parts[] = $k === count($trail) - 1
            ? '<span class="cur">' . e($n['title']) . '</span>'
            : '<a href="index.php?r=doc&id=' . urlencode($n['id']) . '">' . e($n['title']) . '</a>';
    }
    return '<nav class="trail">' . implode('<span class="sep">/</span>', $parts) . '</nav>';
}

function prev_next_html(string $id): string
{
    $order = doc_flat_order();
    $pos   = array_search($id, $order, true);
    if ($pos === false) {
        return '';
    }
    $prev = $pos > 0 ? doc_get($order[$pos - 1]) : null;
    $next = isset($order[$pos + 1]) ? doc_get($order[$pos + 1]) : null;
    if (!$prev && !$next) {
        return '';
    }
    $html = '<nav class="prevnext">';
    if ($prev) {
        $html .= '<a class="pn prev" href="index.php?r=doc&id=' . urlencode($prev['id']) . '">'
               . '<span class="lbl">上一节</span><span class="ttl">' . e($prev['title']) . '</span></a>';
    }
    if ($next) {
        $html .= '<a class="pn next" href="index.php?r=doc&id=' . urlencode($next['id']) . '">'
               . '<span class="lbl">下一节</span><span class="ttl">' . e($next['title']) . '</span></a>';
    }
    return $html . '</nav>';
}

function tag_list_html(array $tags, string $base = 'index.php?tag='): string
{
    if (!$tags) {
        return '';
    }
    $html = '<div class="tags">';
    foreach ($tags as $t) {
        $html .= '<a class="tag" href="' . e($base . urlencode($t)) . '">' . e($t) . '</a>';
    }
    return $html . '</div>';
}

function tag_cloud_html(string $active = ''): string
{
    $tags   = tags_all();
    $counts = tags_counts();
    if (!$tags) {
        return '';
    }
    $html = '<div class="tagcloud">';
    foreach ($tags as $t) {
        $n = $counts[$t] ?? 0;
        $on = $t === $active ? ' on' : '';
        $html .= '<a class="tag' . $on . '" href="index.php?tag=' . urlencode($t) . '">'
               . e($t) . ($n > 0 ? '<i>' . $n . '</i>' : '') . '</a>';
    }
    return $html . '</div>';
}

function flash_html(?array $flash): string
{
    if (!$flash) {
        return '';
    }
    $cls = $flash['type'] === 'ok' ? 'ok' : 'err';
    return '<div class="flash ' . $cls . '">' . e($flash['text']) . '</div>';
}

function options_parent(array $map, ?string $sel, string $excludeId = ''): string
{
    $html = '<option value="">（顶级章节）</option>';
    foreach ($map as $id => $n) {
        if ($id === $excludeId) {
            continue;
        }
        $html .= '<option value="' . e($id) . '"' . ($n['parent'] === $sel ? ' selected' : '') . '>'
               . str_repeat(' ', depth_of($map, $id)) . e($n['title']) . '</option>';
    }
    return $html;
}

function depth_of(array $map, string $id): int
{
    $d = 0;
    $cur = $map[$id]['parent'] ?? null;
    $guard = 0;
    while ($cur !== null && isset($map[$cur]) && $guard++ < 20) {
        $d++;
        $cur = $map[$cur]['parent'] ?? null;
    }
    return $d;
}

function page_head(string $title, string $active = 'home'): void
{
    $q = param('q');
    ?>
<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title><?= e($title) ?> · <?= e(APP_NAME) ?></title>
<meta name="description" content="<?= e(SITE_TAGLINE) ?>">
<style><?= page_css() ?></style>
</head>
<body>
<header class="topbar">
  <div class="bar-in">
    <a class="logo" href="index.php">
      <span class="mark">⚛</span><span class="txt"><?= e(APP_NAME) ?></span>
    </a>
    <nav class="topnav">
      <a href="index.php" class="<?= $active === 'home' ? 'on' : '' ?>">文档首页</a>
      <a href="index.php?r=tags">标签</a>
      <?php if (is_login()): ?>
        <a href="index.php?r=admin" class="<?= $active === 'admin' ? 'on' : '' ?>">后台管理</a>
        <form method="post" action="index.php?r=admin" class="inline">
          <input type="hidden" name="act" value="logout">
          <?= csrf_field() ?>
          <button class="linkbtn" type="submit">退出</button>
        </form>
      <?php else: ?>
        <a href="index.php?r=admin/login" class="<?= $active === 'admin' ? 'on' : '' ?>">登录</a>
      <?php endif; ?>
    </nav>
    <form class="searchbox" method="get" action="index.php">
      <input type="hidden" name="r" value="search">
      <input type="search" name="q" value="<?= e($q) ?>" placeholder="搜索文档…">
      <button type="submit">搜索</button>
    </form>
  </div>
</header>
<div class="flashwrap"><?= flash_html(take_flash()) ?></div>
    <?php
}

function page_foot(): void
{
    ?>
<footer class="foot">
  <?= e(APP_NAME) ?> v<?= e(APP_VERSION) ?> · 共 <?= doc_total() ?> 个章节 · 数据存于 data/ 目录
</footer>
<script><?= page_js() ?></script>
</body>
</html>
    <?php
}

function page_css(): string
{
    return <<<'CSS'
:root{
  --bg:#0f1115; --panel:#161920; --panel-2:#1c2029; --panel-3:#222732;
  --text:#e3e6ec; --muted:#8b93a5; --faint:#5b6474;
  --border:#272c37; --border-soft:#1f242e;
  --accent:#2ea043; --accent-dim:rgba(46,160,67,.14);
  --ok:#4ec9a0; --warn:#d9a84e; --err:#f07178;
  --kw:#c586c0; --str:#a5d6a7; --com:#6a737d; --num:#e5c07b; --fn:#61afef; --bi:#56b6c2;
  --code-bg:#12151b;
  --mono:"JetBrains Mono","Cascadia Code",Consolas,"Courier New",monospace;
}
*{margin:0;padding:0;box-sizing:border-box}
html{scroll-behavior:smooth}
body{background:var(--bg);color:var(--text);line-height:1.75;
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif;
  display:flex;flex-direction:column;min-height:100vh}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
code,kbd,pre{font-family:var(--mono)}

.topbar{position:sticky;top:0;z-index:50;background:rgba(15,17,21,.92);
  backdrop-filter:blur(8px);border-bottom:1px solid var(--border)}
.bar-in{max-width:1360px;margin:0 auto;padding:0 20px;height:56px;
  display:flex;align-items:center;gap:20px}
.logo{display:flex;align-items:center;gap:8px;font-weight:700;font-size:16px;color:var(--text);white-space:nowrap}
.logo:hover{text-decoration:none}
.logo .mark{color:var(--accent);font-size:18px}
.topnav{display:flex;align-items:center;gap:4px;margin-left:8px}
.topnav a,.linkbtn{padding:6px 12px;border-radius:6px;color:var(--muted);font-size:13.5px;
  background:none;border:none;cursor:pointer;font-family:inherit}
.topnav a:hover,.linkbtn:hover{background:var(--panel-2);color:var(--text);text-decoration:none}
.topnav a.on{color:var(--accent);background:var(--accent-dim)}
.inline{display:inline}
.searchbox{margin-left:auto;display:flex;gap:6px}
.searchbox input{width:230px;padding:7px 12px;border-radius:6px;border:1px solid var(--border);
  background:var(--panel-2);color:var(--text);font-size:13px;font-family:inherit}
.searchbox input:focus{outline:none;border-color:var(--accent)}
.searchbox button{padding:7px 14px;border-radius:6px;border:none;background:var(--accent);
  color:#06202e;font-weight:600;font-size:13px;cursor:pointer;white-space:nowrap;flex:none}
.searchbox button:hover{filter:brightness(1.1)}

.flashwrap{max-width:1360px;margin:0 auto;padding:0 20px;width:100%}
.flash{margin:12px 0 0;padding:10px 14px;border-radius:6px;font-size:13.5px}
.flash.ok{background:rgba(78,201,160,.12);border:1px solid rgba(78,201,160,.3);color:var(--ok)}
.flash.err{background:rgba(240,113,120,.12);border:1px solid rgba(240,113,120,.3);color:var(--err)}

.wrap{max-width:1360px;margin:0 auto;padding:22px 20px 40px;width:100%;
  display:grid;grid-template-columns:270px minmax(0,1fr);gap:26px;flex:1}
.side{position:sticky;top:78px;align-self:start;max-height:calc(100vh - 100px);
  overflow-y:auto;padding-right:6px}
.card{background:var(--panel);border:1px solid var(--border);border-radius:10px;
  padding:18px 20px;margin-bottom:18px}
.card h3{font-size:14px;color:var(--muted);font-weight:600;margin-bottom:12px;
  text-transform:uppercase;letter-spacing:.6px}

.tree{list-style:none;padding-left:14px}
.tree.root{padding-left:0}
.tree li{margin:1px 0}
.tree-row{display:flex;align-items:center;gap:4px;border-radius:6px}
.tree-row:hover{background:var(--panel-2)}
.tree-row a{flex:1;padding:6px 8px;color:var(--muted);font-size:13.5px;
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tree-row a:hover{color:var(--text);text-decoration:none}
.tree li.cur>.tree-row{background:var(--accent-dim)}
.tree li.cur>.tree-row a{color:var(--accent);font-weight:600}
.caret{width:14px;height:14px;flex:none;cursor:pointer;position:relative}
.caret:not(.leaf)::before{content:"";position:absolute;left:3px;top:3px;
  border:4px solid transparent;border-left-color:var(--faint);transition:transform .15s}
.tree li.collapsed>.tree-row .caret::before{transform:rotate(-90deg)}
.caret.leaf::before{content:"";position:absolute;left:6px;top:6px;width:3px;height:3px;
  border-radius:50%;background:var(--faint)}
.tree li.collapsed>ul{display:none}
.tagcloud{display:flex;flex-wrap:wrap;gap:6px}
.tag{display:inline-block;padding:3px 10px;border-radius:20px;font-size:12px;
  background:var(--panel-3);color:var(--muted);border:1px solid transparent}
.tag:hover{background:var(--accent-dim);color:var(--accent);text-decoration:none}
.tag.on{background:var(--accent-dim);color:var(--accent);border-color:var(--accent)}
.tag i{font-style:normal;opacity:.55;margin-left:4px;font-size:11px}

.doc-head{padding-bottom:16px;border-bottom:1px solid var(--border);margin-bottom:22px}
.trail{font-size:12.5px;color:var(--faint);margin-bottom:10px}
.trail a{color:var(--faint)}
.trail a:hover{color:var(--accent)}
.trail .sep{margin:0 6px;opacity:.5}
.trail .cur{color:var(--muted)}
.doc-title{font-size:28px;font-weight:700;line-height:1.3;margin-bottom:8px}
.doc-meta{display:flex;flex-wrap:wrap;gap:8px;align-items:center;font-size:12.5px;color:var(--faint)}
.doc-meta .dot{opacity:.4}
.desc{margin-top:10px;color:var(--muted);font-size:14px}
.tags{display:flex;flex-wrap:wrap;gap:6px;margin-top:12px}

.md-body{font-size:15px}
.md-body>*:first-child{margin-top:0}
.md-body h1,.md-body h2,.md-body h3,.md-body h4{margin:30px 0 14px;line-height:1.35;font-weight:650}
.md-body h1{font-size:24px;padding-bottom:9px;border-bottom:1px solid var(--border)}
.md-body h2{font-size:20px;padding-bottom:7px;border-bottom:1px solid var(--border-soft)}
.md-body h3{font-size:17px}
.md-body h4{font-size:15px;color:var(--muted)}
.md-body p{margin:13px 0}
.md-body ul,.md-body ol{margin:13px 0 13px 24px}
.md-body li{margin:5px 0}
.md-body a{border-bottom:1px solid rgba(46,160,67,.3)}
.md-body blockquote{margin:15px 0;padding:10px 16px;border-left:3px solid var(--accent);
  background:var(--panel-2);border-radius:0 6px 6px 0;color:var(--muted)}
.md-body hr{margin:26px 0;border:none;border-top:1px solid var(--border)}
.md-body img{max-width:100%;border-radius:8px;border:1px solid var(--border);margin:8px 0}
.md-body code{background:var(--panel-3);padding:2px 6px;border-radius:4px;font-size:13px;color:#e8b4b8}
.md-body mark{background:rgba(217,168,78,.25);color:var(--warn);padding:1px 3px;border-radius:3px}
.md-body del{color:var(--faint)}
.table-wrap{overflow-x:auto;margin:16px 0}
.md-body table{border-collapse:collapse;width:100%;font-size:13.5px}
.md-body th,.md-body td{border:1px solid var(--border);padding:8px 12px;text-align:left}
.md-body th{background:var(--panel-2);font-weight:600}
.md-body tbody tr:nth-child(even){background:rgba(255,255,255,.015)}

.md-code{position:relative;margin:16px 0;padding:14px 16px;background:var(--code-bg);
  border:1px solid var(--border);border-radius:8px;overflow-x:auto;line-height:1.6}
.md-code code{background:none;padding:0;font-size:12.8px;color:#cdd3dd}
.md-code[data-lang]:not([data-lang=""])::before{content:attr(data-lang);position:absolute;
  top:6px;right:10px;font-size:10.5px;color:var(--faint);text-transform:uppercase;letter-spacing:.5px}
.tk-kw{color:var(--kw)} .tk-str{color:var(--str)} .tk-com{color:var(--com);font-style:italic}
.tk-num{color:var(--num)} .tk-fn{color:var(--fn)} .tk-bi{color:var(--bi)}

.prevnext{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:26px 0 8px}
.pn{display:block;padding:12px 16px;background:var(--panel);border:1px solid var(--border);
  border-radius:8px}
.pn:hover{border-color:var(--accent);text-decoration:none}
.pn .lbl{display:block;font-size:11.5px;color:var(--faint);margin-bottom:3px}
.pn .ttl{color:var(--text);font-size:14px}
.pn.next{text-align:right}

.list-card{display:block;padding:16px 18px;background:var(--panel);border:1px solid var(--border);
  border-radius:10px;margin-bottom:12px;color:inherit}
.list-card:hover{border-color:var(--accent);text-decoration:none;background:var(--panel-2)}
.list-card h4{font-size:16px;margin-bottom:6px;color:var(--text)}
.list-card:hover h4{color:var(--accent)}
.list-card .d{font-size:13.5px;color:var(--muted)}
.list-card .m{font-size:12px;color:var(--faint);margin-top:8px;display:flex;gap:8px;flex-wrap:wrap}
mark{background:rgba(217,168,78,.3);color:var(--warn);padding:0 2px;border-radius:2px}

.grid2{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}
.grid2 .list-card{margin:0}

.empty{text-align:center;padding:60px 20px;color:var(--faint)}
.pager{display:flex;gap:6px;justify-content:center;margin-top:22px;flex-wrap:wrap}
.pager a,.pager span{padding:6px 12px;border:1px solid var(--border);border-radius:6px;
  font-size:13px;color:var(--muted)}
.pager a:hover{background:var(--panel-2);color:var(--accent);text-decoration:none}
.pager span.on{background:var(--accent-dim);border-color:var(--accent);color:var(--accent)}

label{display:block;margin:14px 0 6px;font-size:13px;color:var(--muted);font-weight:500}
input[type=text],input[type=password],input[type=search],select,textarea{
  width:100%;padding:9px 12px;border-radius:7px;border:1px solid var(--border);
  background:var(--panel-2);color:var(--text);font-size:14px;font-family:inherit}
input:focus,select:focus,textarea:focus{outline:none;border-color:var(--accent)}
textarea{min-height:420px;resize:vertical;font-family:var(--mono);font-size:13.5px;line-height:1.7}
.btn{display:inline-block;padding:9px 18px;border-radius:7px;border:none;background:var(--accent);
  color:#06202e;font-weight:600;font-size:14px;cursor:pointer;font-family:inherit}
.btn:hover{filter:brightness(1.1);text-decoration:none}
.btn.ghost{background:var(--panel-3);color:var(--text)}
.btn.danger{background:var(--err);color:#2b0b0d}
.btn.sm{padding:5px 11px;font-size:12.5px}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.checks{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0 4px}
.checks label{display:flex;align-items:center;gap:6px;margin:0;padding:5px 11px;
  background:var(--panel-2);border-radius:20px;font-size:13px;cursor:pointer}
.checks input{width:auto;accent-color:var(--accent)}

.admin-list{width:100%;border-collapse:collapse;font-size:13.5px}
.admin-list th,.admin-list td{padding:9px 10px;border-bottom:1px solid var(--border-soft);text-align:left}
.admin-list th{color:var(--faint);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.5px}
.admin-list tr:hover{background:var(--panel-2)}
.admin-list .ops{display:flex;gap:6px;flex-wrap:wrap}
.rev-item{display:flex;align-items:center;gap:12px;padding:11px 0;border-bottom:1px solid var(--border-soft)}
.rev-no{font-family:var(--mono);color:var(--accent);font-size:13px;min-width:52px}
.rev-meta{flex:1;font-size:12.5px;color:var(--faint)}
.editor-toolbar{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px}
.editor-toolbar button{padding:4px 10px;font-size:12px;background:var(--panel-2);
  border:1px solid var(--border);border-radius:6px;color:var(--muted);cursor:pointer;font-family:inherit}
.editor-toolbar button:hover{color:var(--accent);border-color:var(--accent)}
.preview-pane{margin-top:18px;padding:18px 20px;background:var(--panel);border:1px solid var(--border);
  border-radius:10px;display:none}
.preview-pane.on{display:block}
.sidenote{font-size:12.5px;color:var(--faint);margin-top:6px}
.foot{max-width:1360px;margin:0 auto;padding:18px 20px 28px;width:100%;
  border-top:1px solid var(--border-soft);color:var(--faint);font-size:12.5px}

@media (max-width:900px){
  .wrap{grid-template-columns:1fr}
  .side{position:static;max-height:none}
  .searchbox input{width:130px}
  .topnav a,.linkbtn{padding:6px 8px}
  .prevnext{grid-template-columns:1fr}
}
CSS;
}

function page_js(): string
{
    return <<<'JS'
(function () {
  'use strict';
  document.querySelectorAll('.caret:not(.leaf)').forEach(function (c) {
    c.addEventListener('click', function (ev) {
      ev.preventDefault();
      ev.stopPropagation();
      var li = c.closest('li');
      if (li) li.classList.toggle('collapsed');
    });
  });
  document.querySelectorAll('[data-confirm]').forEach(function (f) {
    f.addEventListener('submit', function (ev) {
      if (!window.confirm(f.getAttribute('data-confirm'))) ev.preventDefault();
    });
  });
})();
JS;
}

/* ══════════════════════════════════════════════════════
   7. 页面
   ══════════════════════════════════════════════════════ */

function front_sidebar(string $activeId, string $activeTag = ''): void
{
    ?>
    <aside class="side">
      <div class="card">
        <h3>文档目录</h3>
        <?php $tree = render_tree_html(null, $activeId);
              echo $tree !== '' ? $tree : '<p class="sidenote">还没有章节</p>'; ?>
      </div>
      <div class="card">
        <h3>标签</h3>
        <?php $cloud = tag_cloud_html($activeTag);
              echo $cloud !== '' ? $cloud : '<p class="sidenote">暂无标签</p>'; ?>
      </div>
    </aside>
    <?php
}

function pager_html(string $base, int $page, int $totalPage): string
{
    if ($totalPage <= 1) {
        return '';
    }
    $html = '<nav class="pager">';
    if ($page > 1) {
        $html .= '<a href="' . e($base . '&p=' . ($page - 1)) . '">上一页</a>';
    }
    for ($i = 1; $i <= $totalPage; $i++) {
        $html .= $i === $page
            ? '<span class="on">' . $i . '</span>'
            : '<a href="' . e($base . '&p=' . $i) . '">' . $i . '</a>';
    }
    if ($page < $totalPage) {
        $html .= '<a href="' . e($base . '&p=' . ($page + 1)) . '">下一页</a>';
    }
    return $html . '</nav>';
}

function render_home(): void
{
    $tag       = param('tag');
    $page      = max(1, (int)param('p', '1'));
    $list      = [];
    foreach (doc_flat_order() as $id) {
        $n = doc_get($id);
        if (!$n) {
            continue;
        }
        if ($tag !== '' && !in_array($tag, $n['tags'], true)) {
            continue;
        }
        $list[] = $n;
    }
    $total     = count($list);
    $totalPage = max(1, (int)ceil($total / PER_PAGE));
    $page      = min($page, $totalPage);
    $slice     = array_slice($list, ($page - 1) * PER_PAGE, PER_PAGE);
    $all       = doc_nodes();

    page_head($tag !== '' ? ('标签：' . $tag) : APP_NAME, 'home');
    ?>
    <div class="wrap">
      <?php front_sidebar('', $tag); ?>
      <main>
        <?php if ($tag !== ''): ?>
          <div class="doc-head">
            <h1 class="doc-title">标签：<?= e($tag) ?></h1>
            <div class="doc-meta">共 <?= $total ?> 个章节 · <a href="index.php">清除筛选</a></div>
          </div>
        <?php else: ?>
          <div class="doc-head">
            <h1 class="doc-title"><?= e(APP_NAME) ?></h1>
            <div class="doc-meta"><span><?= e(SITE_TAGLINE) ?></span></div>
            <div class="desc">共 <?= $total ?> 个章节，按目录顺序排列。</div>
          </div>
        <?php endif; ?>

        <?php if (!$slice): ?>
          <div class="card"><div class="empty">暂无文档内容</div></div>
        <?php else: ?>
          <?php foreach ($slice as $n): ?>
            <a class="list-card" href="index.php?r=doc&id=<?= e($n['id']) ?>">
              <h4><?= str_repeat('· ', max(0, depth_of($all, $n['id']) - 1)) ?><?= e($n['title']) ?></h4>
              <?php if ($n['desc']): ?><div class="d"><?= e($n['desc']) ?></div><?php endif; ?>
              <div class="m">
                <span><?= e($n['updatedAt']) ?></span>
                <?php foreach ($n['tags'] as $t): ?>
                  <span class="tag"><?= e($t) ?></span>
                <?php endforeach; ?>
              </div>
            </a>
          <?php endforeach; ?>
          <?php echo pager_html('index.php' . ($tag !== '' ? '?tag=' . urlencode($tag) : ''), $page, $totalPage); ?>
        <?php endif; ?>
      </main>
    </div>
    <?php
    page_foot();
}

function render_doc(): void
{
    $id = param('id');
    $n  = doc_get($id);
    if (!$n) {
        page_head('未找到', 'home');
        ?>
        <div class="wrap"><main><div class="card">
          <div class="empty">章节不存在或已被删除<br><br><a class="btn" href="index.php">返回首页</a></div>
        </div></main></div>
        <?php
        page_foot();
        return;
    }

    $rev     = (int)param('rev');
    $revData = $rev > 0 ? revision_get($id, $rev) : null;
    $show    = $revData ?: $n;

    page_head($show['title'], 'home');
    ?>
    <div class="wrap">
      <?php front_sidebar($id); ?>
      <main>
        <?php if ($revData): ?>
          <div class="flash ok" style="margin:0 0 16px">
            正在查看修订 #<?= (int)$revData['rev'] ?>（存档于 <?= e($revData['time']) ?>），非当前内容。
            <a href="index.php?r=doc&amp;id=<?= e($id) ?>">返回当前版本</a>
          </div>
        <?php endif; ?>
        <div class="doc-head">
          <?= trail_html(doc_trail($id)) ?>
          <h1 class="doc-title"><?= e($show['title']) ?></h1>
          <div class="doc-meta">
            <span>更新于 <?= e($show['updatedAt'] ?? $n['updatedAt']) ?></span>
            <?php if (!$revData && $n['createdAt'] !== $n['updatedAt']): ?>
              <span class="dot">·</span><span>创建于 <?= e($n['createdAt']) ?></span>
            <?php endif; ?>
            <span class="dot">·</span>
            <span>修订 <?= count(revision_list($id)) ?> 版</span>
            <?php if (is_login()): ?>
              <span class="dot">·</span>
              <a href="index.php?r=admin/edit&id=<?= e($id) ?>">编辑</a>
              <span class="dot">·</span>
              <a href="index.php?r=admin/revisions&id=<?= e($id) ?>">修订历史</a>
            <?php endif; ?>
          </div>
          <?php if ($show['desc']): ?><div class="desc"><?= e($show['desc']) ?></div><?php endif; ?>
          <?= tag_list_html($show['tags']) ?>
        </div>

        <article class="md-body"><?= md_render($show['content']) ?></article>

        <?php if (!$revData) { echo prev_next_html($id); } ?>
      </main>
    </div>
    <?php
    page_foot();
}

function render_search(): void
{
    $q    = param('q');
    $hits = search_docs($q);

    page_head($q !== '' ? ('搜索：' . $q) : '搜索', 'home');
    ?>
    <div class="wrap">
      <?php front_sidebar(''); ?>
      <main>
        <div class="doc-head">
          <h1 class="doc-title"><?= $q !== '' ? '搜索「' . e($q) . '」' : '搜索' ?></h1>
          <div class="doc-meta"><?= $q !== '' ? ('找到 ' . count($hits) . ' 条结果') : '在上方输入关键词检索全文' ?></div>
        </div>

        <?php if (!$hits): ?>
          <div class="card"><div class="empty"><?= $q !== '' ? '没有匹配的内容' : '请输入关键词' ?></div></div>
        <?php else: ?>
          <?php foreach ($hits as $h): $nd = $h['node'];
                $src = (mb_stripos($h['plain'], $q, 0, 'UTF-8') !== false)
                     ? $h['plain']
                     : ($nd['desc'] !== '' ? $nd['desc'] : $h['plain']); ?>
            <a class="list-card" href="index.php?r=doc&id=<?= e($nd['id']) ?>">
              <h4><?= highlight_kw($nd['title'], $q) ?></h4>
              <div class="d"><?= highlight_kw(excerpt_around($src, $q), $q) ?></div>
              <div class="m">
                <span>命中：<?= e(implode(' / ', $h['where'])) ?></span>
                <span><?= e($nd['updatedAt']) ?></span>
              </div>
            </a>
          <?php endforeach; ?>
        <?php endif; ?>
      </main>
    </div>
    <?php
    page_foot();
}

function render_tags(): void
{
    $counts = tags_counts();
    $tag    = param('tag');
    $list   = [];
    foreach (doc_flat_order() as $id) {
        $n = doc_get($id);
        if (!$n) {
            continue;
        }
        if ($tag !== '' && !in_array($tag, $n['tags'], true)) {
            continue;
        }
        $list[] = $n;
    }

    page_head('标签', 'home');
    ?>
    <div class="wrap">
      <?php front_sidebar('', $tag); ?>
      <main>
        <div class="doc-head">
          <h1 class="doc-title">标签</h1>
          <div class="doc-meta"><?= $tag !== '' ? ('标签「' . e($tag) . '」下共 ' . count($list) . ' 个章节 · <a href="index.php?r=tags">返回全部</a>') : '按标签浏览文档' ?></div>
        </div>

        <?php if ($tag === ''): ?>
          <div class="card"><div class="tagcloud"><?php echo tag_cloud_html(); ?></div></div>
        <?php endif; ?>

        <?php if (!$list): ?>
          <div class="card"><div class="empty">该标签下暂无文档</div></div>
        <?php else: ?>
          <?php foreach ($list as $n): ?>
            <a class="list-card" href="index.php?r=doc&id=<?= e($n['id']) ?>">
              <h4><?= e($n['title']) ?></h4>
              <?php if ($n['desc']): ?><div class="d"><?= e($n['desc']) ?></div><?php endif; ?>
              <div class="m"><span><?= e($n['updatedAt']) ?></span></div>
            </a>
          <?php endforeach; ?>
        <?php endif; ?>
      </main>
    </div>
    <?php
    page_foot();
}

function render_login(): void
{
    if (is_login()) {
        redirect_to('index.php?r=admin');
    }
    page_head('登录', 'admin');
    ?>
    <div class="wrap" style="grid-template-columns:1fr;max-width:520px">
      <main>
        <div class="card">
          <h3 style="margin-bottom:16px">管理员登录</h3>
          <form method="post" action="index.php?r=admin/login">
            <?= csrf_field() ?>
            <input type="hidden" name="act" value="login">
            <label>账号</label>
            <input type="text" name="user" required autofocus autocomplete="username" placeholder="<?= e(ADMIN_USER) ?>">
            <label>密码</label>
            <input type="password" name="pass" required autocomplete="current-password">
            <div class="row" style="margin-top:18px">
              <button class="btn" type="submit">登录</button>
              <a class="btn ghost" href="index.php">返回</a>
            </div>
          </form>
          <p class="sidenote">初始账号来自 data/config.json（默认 <?= e(ADMIN_USER) ?> / <?= e(ADMIN_PASS) ?>）。登录后请立即修改，或改配置后删除 data/admin.json 重建。</p>
        </div>
      </main>
    </div>
    <?php
    page_foot();
}

function admin_head(string $active): void
{
    page_head('后台管理', 'admin');
    ?>
    <div class="wrap" style="grid-template-columns:220px minmax(0,1fr)">
      <aside class="side">
        <div class="card">
          <h3>管理</h3>
          <ul class="tree root">
            <li><div class="tree-row"><a href="index.php?r=admin">章节管理</a></div></li>
            <li><div class="tree-row"><a href="index.php?r=admin/edit&amp;new=1">新建章节</a></div></li>
            <li><div class="tree-row"><a href="index.php?r=admin/tags">标签库</a></div></li>
            <li><div class="tree-row"><a href="index.php?r=admin/account">修改密码</a></div></li>
            <li><div class="tree-row"><a href="index.php">查看前台</a></div></li>
          </ul>
        </div>
      </aside>
      <main>
    <?php
}

function admin_foot(): void
{
    ?>
      </main>
    </div>
    <?php
    page_foot();
}

function render_admin(): void
{
    require_login();
    $all = doc_nodes();
    admin_head('admin');
    ?>
        <div class="card">
          <div class="row" style="justify-content:space-between;margin-bottom:14px">
            <h3 style="margin:0">章节管理（<?= count($all) ?>）</h3>
            <a class="btn sm" href="index.php?r=admin/edit&amp;new=1">+ 新建章节</a>
          </div>
          <?php if (!$all): ?>
            <div class="empty">还没有章节</div>
          <?php else: ?>
            <table class="admin-list">
              <thead><tr><th>标题</th><th>标签</th><th>更新时间</th><th style="width:290px">操作</th></tr></thead>
              <tbody>
              <?php foreach (doc_flat_order() as $id):
                    $n = $all[$id] ?? null; if (!$n) continue; ?>
                <tr>
                  <td>
                    <span style="color:var(--faint)"><?= str_repeat('└ ', max(0, depth_of($all, $id) - 1)) ?></span>
                    <a href="index.php?r=doc&amp;id=<?= e($id) ?>"><?= e($n['title']) ?></a>
                  </td>
                  <td><?= implode(' ', array_map(static fn($t) => '<span class="tag">' . e($t) . '</span>', $n['tags'])) ?: '—' ?></td>
                  <td style="color:var(--faint);font-size:12.5px"><?= e($n['updatedAt']) ?></td>
                  <td>
                    <div class="ops">
                      <a class="btn sm ghost" href="index.php?r=admin/edit&amp;id=<?= e($id) ?>">编辑</a>
                      <a class="btn sm ghost" href="index.php?r=admin/revisions&amp;id=<?= e($id) ?>">修订<?= count(revision_list($id)) ?></a>
                      <?php foreach ([['up', '上移'], ['down', '下移'], ['out', '升级']] as [$d, $label]): ?>
                        <form method="post" action="index.php?r=admin" class="inline">
                          <input type="hidden" name="act" value="move">
                          <input type="hidden" name="id" value="<?= e($id) ?>">
                          <input type="hidden" name="dir" value="<?= $d ?>">
                          <?= csrf_field() ?>
                          <button class="btn sm ghost" type="submit"><?= $label ?></button>
                        </form>
                      <?php endforeach; ?>
                      <form method="post" action="index.php?r=admin" class="inline"
                            data-confirm="确定删除「<?= e($n['title']) ?>」及其所有子章节？">
                        <input type="hidden" name="act" value="delete">
                        <input type="hidden" name="id" value="<?= e($id) ?>">
                        <?= csrf_field() ?>
                        <button class="btn sm danger" type="submit">删除</button>
                      </form>
                    </div>
                  </td>
                </tr>
              <?php endforeach; ?>
              </tbody>
            </table>
          <?php endif; ?>
        </div>
    <?php
    admin_foot();
}

function render_edit(): void
{
    require_login();
    $all  = doc_nodes();
    $id   = param('id');
    $isNew = ($id === '' || !isset($all[$id]));
    $n = $isNew
        ? ['id' => '', 'title' => '', 'desc' => '', 'content' => '', 'parent' => null, 'tags' => []]
        : $all[$id];
    $tagSet = array_flip(tags_all());

    admin_head('admin');
    ?>
        <div class="card">
          <h3><?= $isNew ? '新建章节' : '编辑章节' ?></h3>
          <form method="post" action="index.php?r=admin/save">
            <?= csrf_field() ?>
            <input type="hidden" name="act" value="save">
            <input type="hidden" name="id" value="<?= e($isNew ? '' : $id) ?>">

            <label>标题</label>
            <input type="text" name="title" required value="<?= e($n['title']) ?>" placeholder="章节标题">

            <label>简介（列表页摘要）</label>
            <input type="text" name="desc" value="<?= e($n['desc']) ?>" placeholder="一句话说明本章内容">

            <label>父级章节</label>
            <select name="parent"><?= options_parent($all, $n['parent'], $isNew ? '' : $id) ?></select>
            <p class="sidenote">不能选择自己或自己的子章节，否则会形成循环。</p>

            <label>标签（可多选）</label>
            <div class="checks">
              <?php foreach (tags_all() as $t): ?>
                <label><input type="checkbox" name="tags[]" value="<?= e($t) ?>" <?= in_array($t, $n['tags']) ? 'checked' : '' ?>> <?= e($t) ?></label>
              <?php endforeach; ?>
            </div>

            <label>正文（Markdown）</label>
            <div class="editor-toolbar" id="toolbar">
              <button type="button" data-act="h">H2</button>
              <button type="button" data-act="h2">H3</button>
              <button type="button" data-act="b">粗体</button>
              <button type="button" data-act="i">斜体</button>
              <button type="button" data-act="code">行内代码</button>
              <button type="button" data-act="codeblock">代码块</button>
              <button type="button" data-act="link">链接</button>
              <button type="button" data-act="ul">列表</button>
              <button type="button" data-act="quote">引用</button>
              <button type="button" data-act="table">表格</button>
              <button type="button" data-act="hr">分隔线</button>
              <button type="button" id="pv-toggle">预览</button>
            </div>
            <textarea name="content" id="content" required placeholder="# 标题&#10;&#10;正文内容，支持 Markdown。"><?= e($n['content']) ?></textarea>

            <div class="row" style="margin-top:16px">
              <button class="btn" type="submit"><?= $isNew ? '创建章节' : '保存修改' ?></button>
              <a class="btn ghost" href="index.php?r=admin">取消</a>
              <?php if (!$isNew): ?>
                <a class="btn ghost" href="index.php?r=doc&amp;id=<?= e($id) ?>">查看</a>
              <?php endif; ?>
            </div>
            <?php if (!$isNew): ?>
              <p class="sidenote">保存时会自动把修改前的内容存成一个修订版本。</p>
            <?php endif; ?>
          </form>

          <div class="preview-pane md-body" id="preview"></div>
        </div>
    <?php
    admin_foot();
}

function render_revisions(): void
{
    require_login();
    $all = doc_nodes();
    $id  = param('id');
    $n   = $all[$id] ?? null;
    if (!$n) {
        redirect_to('index.php?r=admin');
    }
    $revs = revision_list($id);

    admin_head('admin');
    ?>
        <div class="card">
          <div class="row" style="justify-content:space-between;margin-bottom:6px">
            <h3 style="margin:0">修订历史 · <?= e($n['title']) ?></h3>
            <a class="btn sm ghost" href="index.php?r=admin/edit&amp;id=<?= e($id) ?>">去编辑</a>
          </div>
          <p class="sidenote">最多保留最近 <?= MAX_REVISIONS ?> 个版本。回滚同样会先存档当前内容。</p>

          <?php if (!$revs): ?>
            <div class="empty">暂无修订记录</div>
          <?php else: ?>
            <div style="margin-top:10px">
              <?php foreach ($revs as $r): ?>
                <div class="rev-item">
                  <span class="rev-no">#<?= (int)$r['rev'] ?></span>
                  <div class="rev-meta">
                    <div><?= e($r['time']) ?></div>
                    <div style="color:var(--muted)"><?= e($r['note'] ?: '—') ?></div>
                    <div style="margin-top:4px">
                      <a href="index.php?r=doc&amp;id=<?= e($id) ?>&amp;rev=<?= (int)$r['rev'] ?>">查看该版本</a>
                    </div>
                  </div>
                  <form method="post" action="index.php?r=admin/revisions" class="inline"
                        data-confirm="确定回滚到 #<?= (int)$r['rev'] ?>？当前内容会先被存档。">
                    <input type="hidden" name="act" value="restore">
                    <input type="hidden" name="id" value="<?= e($id) ?>">
                    <input type="hidden" name="rev" value="<?= (int)$r['rev'] ?>">
                    <?= csrf_field() ?>
                    <button class="btn sm" type="submit">回滚</button>
                  </form>
                </div>
              <?php endforeach; ?>
            </div>
          <?php endif; ?>
        </div>
    <?php
    admin_foot();
}

function render_manage_tags(): void
{
    require_login();
    admin_head('admin');
    ?>
        <div class="card">
          <h3>标签库</h3>
          <p class="sidenote">用逗号或换行分隔。删除标签不会影响章节已有的标签显示。</p>
          <form method="post" action="index.php?r=admin/tags">
            <?= csrf_field() ?>
            <input type="hidden" name="act" value="tags">
            <label>全部标签</label>
            <textarea style="min-height:140px" name="taglib"><?= e(implode('，', tags_all())) ?></textarea>
            <div class="row" style="margin-top:14px">
              <button class="btn" type="submit">保存标签库</button>
              <a class="btn ghost" href="index.php?r=admin">返回</a>
            </div>
          </form>
        </div>
    <?php
    admin_foot();
}

function render_account(): void
{
    require_login();
    $a = admin_load();
    admin_head('admin');
    ?>
        <div class="card" style="max-width:520px">
          <h3>修改密码</h3>
          <form method="post" action="index.php?r=admin/password">
            <?= csrf_field() ?>
            <input type="hidden" name="act" value="password">
            <label>当前密码</label>
            <input type="password" name="old" required autocomplete="current-password">
            <label>新密码（至少 6 位）</label>
            <input type="password" name="new" required minlength="6" autocomplete="new-password">
            <div class="row" style="margin-top:16px">
              <button class="btn" type="submit">更新密码</button>
              <a class="btn ghost" href="index.php?r=admin">返回</a>
            </div>
          </form>
          <p class="sidenote">账号：<?= e((string)($a['username'] ?? '')) ?>（来自 data/config.json）</p>
        </div>
    <?php
    admin_foot();
}

/* ══════════════════════════════════════════════════════
   8. 分发
   ══════════════════════════════════════════════════════ */

$route = param('r', 'home');
switch ($route) {
    case 'doc':        render_doc(); break;
    case 'search':     render_search(); break;
    case 'tags':       render_tags(); break;
    case 'admin':               render_admin(); break;
    case 'admin/login':         render_login(); break;
    case 'admin/edit':          render_edit(); break;
    case 'admin/revisions':     render_revisions(); break;
    case 'admin/tags':          render_manage_tags(); break;
    case 'admin/account':       render_account(); break;
    default:             render_home();
}
