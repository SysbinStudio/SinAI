<?php
/** SysbinPyPak 公共函数：PEP 503 包名规范化、wheel 解析、扫描与 URL 生成。 */
declare(strict_types=1);

require_once __DIR__ . '/config.php';

function pypak_base_url(): string
{
    global $PYPAK_BASE_URL;
    if ($PYPAK_BASE_URL !== '') {
        return rtrim($PYPAK_BASE_URL, '/');
    }
    $script = str_replace('\\', '/', $_SERVER['SCRIPT_NAME'] ?? '/pypak/index.php');
    $pos = strrpos($script, '/pypak/');
    return $pos !== false ? substr($script, 0, $pos) . '/pypak' : '/pypak';
}

/** PEP 503：连续 [-_.] 折叠为单个 '-'，转小写。 */
function pypak_normalize(string $name): string
{
    return strtolower((string) preg_replace('/[-_.]+/', '-', $name));
}

/** 解析标准 wheel 文件名，失败返回 null。 */
function pypak_parse_wheel(string $file): ?array
{
    $pattern = '/^(?P<name>[A-Za-z0-9_.-]+?)-(?P<version>[0-9][A-Za-z0-9_.!+]*)'
        . '(?:-(?P<build>[0-9][A-Za-z0-9_.]*))?'
        . '-(?P<py>[A-Za-z0-9_.]+)-(?P<abi>[A-Za-z0-9_.]+)-(?P<plat>[A-Za-z0-9_.]+)\.whl$/';
    if (!preg_match($pattern, $file, $m)) {
        return null;
    }
    return [
        'name' => $m['name'],
        'norm' => pypak_normalize($m['name']),
        'version' => $m['version'],
        'file' => $file,
    ];
}

/** 按文件大小与修改时间缓存 sha256，避免每次请求重算上百 MB 的 wheel。 */
function pypak_wheel_sha256(string $path): string
{
    static $cache = null;
    $cacheFile = dirname($path) . '/.sha256.json';
    if ($cache === null) {
        $cache = is_file($cacheFile)
            ? (json_decode((string) file_get_contents($cacheFile), true) ?: [])
            : [];
    }
    $key = basename($path);
    $size = (int) filesize($path);
    $mtime = (int) filemtime($path);
    if (isset($cache[$key])
        && ($cache[$key]['size'] ?? -1) === $size
        && ($cache[$key]['mtime'] ?? -1) === $mtime) {
        return (string) $cache[$key]['sha256'];
    }
    $hash = (string) hash_file('sha256', $path);
    $cache[$key] = ['size' => $size, 'mtime' => $mtime, 'sha256' => $hash];
    @file_put_contents($cacheFile, json_encode($cache), LOCK_EX);
    return $hash;
}

function pypak_wheels(): array
{
    global $PYPAK_PACKAGES_DIR;
    $out = [];
    foreach (glob($PYPAK_PACKAGES_DIR . '/*.whl') ?: [] as $path) {
        if (!is_file($path)) {
            continue;
        }
        $info = pypak_parse_wheel(basename($path));
        if ($info === null) {
            continue;
        }
        $info['size'] = (int) filesize($path);
        $info['sha256'] = pypak_wheel_sha256($path);
        $info['mtime'] = (int) filemtime($path);
        $out[] = $info;
    }
    usort($out, static fn(array $a, array $b): int => strcmp($a['file'], $b['file']));
    return $out;
}

function pypak_packages(): array
{
    $pkgs = [];
    foreach (pypak_wheels() as $w) {
        $norm = $w['norm'];
        if (!isset($pkgs[$norm])) {
            $pkgs[$norm] = ['name' => $w['name'], 'versions' => []];
        }
        $pkgs[$norm]['versions'][] = $w['version'];
    }
    foreach ($pkgs as &$pkg) {
        $pkg['versions'] = array_values(array_unique($pkg['versions']));
        usort($pkg['versions'], 'version_compare');
    }
    unset($pkg);
    ksort($pkgs);
    return $pkgs;
}

/** 生成带 sha256 片段的 wheel 下载地址，pip 会自动校验完整性。 */
function pypak_wheel_url(array $wheel): string
{
    return pypak_base_url() . '/packages/' . rawurlencode($wheel['file'])
        . '#sha256=' . $wheel['sha256'];
}

function pypak_human_size(int $bytes): string
{
    if ($bytes < 1024) {
        return $bytes . ' B';
    }
    if ($bytes < 1024 * 1024) {
        return round($bytes / 1024, 1) . ' KB';
    }
    return round($bytes / (1024 * 1024), 2) . ' MB';
}

/** 给 bash 命令加语法高亮（与 WebWiki 同款 token 配色），仅用于展示，复制仍取原文。 */
function pypak_highlight_bash(string $cmd): string
{
    $tokens = preg_split('/(\s+)/', $cmd, -1, PREG_SPLIT_DELIM_CAPTURE) ?: [];
    $out = '';
    $first = true;
    $subcmds = ['install', 'upgrade', 'uninstall', 'list', 'show', 'search', 'download', 'wheel'];
    foreach ($tokens as $tok) {
        if (trim($tok) === '') {
            $out .= $tok;
            continue;
        }
        $esc = htmlspecialchars($tok, ENT_QUOTES, 'UTF-8');
        if ($first) {
            $cls = 'tk-fn';
            $first = false;
        } elseif (preg_match('/^--?[A-Za-z0-9_-]+$/', $tok)) {
            $cls = 'tk-bi';
        } elseif (preg_match('#^https?://#', $tok)) {
            $cls = 'tk-str';
        } elseif (in_array($tok, $subcmds, true)) {
            $cls = 'tk-kw';
        } elseif (preg_match('/^"?[A-Za-z0-9_.-]+(>=|==|~=|<=|>|<)[^"]*"?$/', $tok)) {
            $cls = 'tk-num';
        } elseif (preg_match('/^[A-Za-z0-9_.-]+$/', $tok)) {
            $cls = 'tk-num';
        } else {
            $out .= $esc;
            continue;
        }
        $out .= '<span class="' . $cls . '">' . $esc . '</span>';
    }
    return $out;
}

/** 给 Python 框架示例加轻量语法高亮，复用 bash 代码块同款 token 配色。 */
function pypak_highlight_python(string $code): string
{
    static $keywords = ['import', 'from', 'for', 'in', 'if', 'else', 'elif', 'def',
        'class', 'return', 'as', 'not', 'and', 'or', 'while', 'try', 'except', 'with',
        'pass', 'raise', 'None', 'True', 'False'];
    static $symbols = ['Linear', 'ReLU', 'Sequential', 'MSELoss', 'Adam', 'set_seed',
        'sinai_nn', 'numpy', 'np', 'print', 'range'];
    $pattern = '/("""(?:\\\\.|[^"\\\\])*"""|\'\'\'(?:\\\\.|[^\'\\\\])*\'\'\''
        . '|"(?:\\\\.|[^"\\\\])*"|\'(?:\\\\.|[^\'\\\\])*\'|#.*'
        . '|\b\d+(?:\.\d+)?\b|[A-Za-z_][A-Za-z0-9_]*|\s+|.)/';
    $out = '';
    foreach (preg_split('/\R/', $code) ?: [] as $line) {
        $parts = preg_match_all($pattern, $line, $m) ? $m[1] : [];
        foreach ($parts as $tok) {
            $esc = htmlspecialchars($tok, ENT_QUOTES, 'UTF-8');
            if (trim($tok) === '') {
                $out .= $esc;
                continue;
            }
            if ($tok[0] === '#') {
                $cls = 'tk-com';
            } elseif ($tok[0] === '"' || $tok[0] === "'") {
                $cls = 'tk-str';
            } elseif (ctype_digit($tok)) {
                $cls = 'tk-num';
            } elseif (in_array($tok, $keywords, true)) {
                $cls = 'tk-kw';
            } elseif (in_array($tok, $symbols, true)) {
                $cls = 'tk-fn';
            } else {
                $out .= $esc;
                continue;
            }
            $out .= '<span class="' . $cls . '">' . $esc . '</span>';
        }
        $out .= "\n";
    }
    return rtrim($out, "\n");
}
