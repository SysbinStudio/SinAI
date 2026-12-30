<?php
/** SysbinPyPak 配置：把整个 pypak 目录部署到网站根下的 www/pypak/ 即可。 */
declare(strict_types=1);

// 对外域名（首页安装命令使用）；也可用环境变量 PYPAK_ORIGIN 覆盖
$PYPAK_PUBLIC_ORIGIN = getenv('PYPAK_ORIGIN') ?: 'https://sysbin.top';

// 站点内访问前缀；留空则按当前脚本路径自动推断（默认 /pypak）
$PYPAK_BASE_URL = '';

// wheel 存放目录（相对本文件）
$PYPAK_PACKAGES_DIR = __DIR__ . '/packages';

// 上传口令从环境变量读取，未设置则禁用上传；不要把明文密码写进代码
$PYPAK_TOKEN = getenv('PYPAK_TOKEN') ?: '';
$PYPAK_MAX_UPLOAD = 50 * 1024 * 1024; // 50 MB

// 框架 / 库代码示例（代码块文件相对 pypak 根目录），键为规范化包名
$PYPAK_CODE_EXAMPLES = [
    'sinai' => [
        [
            'title' => '框架用法（像 PyTorch 一样搭网络，纯 NumPy 手写）',
            'lang' => 'python',
            'file' => 'examples/sinai_framework.py',
            'note' => 'Module / Linear / Sequential / Adam / MSELoss 等 API 与 PyTorch 风格一致，默认 CPU，可选 CuPy GPU 后端。',
        ],
    ],
];

// 各包的命令行使用示例（首页安装命令下方展示），键为规范化包名
$PYPAK_USAGE = [
    'sinai' => [
        'sinai ask "你好"',
        'sinai reason "1+1等于几" --no-web',
        'sinai-gui',
        'sinai-api --port 8000',
    ],
];
$PYPAK_USAGE_NOTES = [
    'sinai' => '<code>sinai-gui</code> 是终端交互式对话窗口（不是图形界面），支持多轮上下文与 <code>/cot</code>、<code>/web</code> 等斜杠命令。',
];
