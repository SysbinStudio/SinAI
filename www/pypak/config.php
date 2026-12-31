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

// 包介绍（首页顶部展示），键为规范化包名
$PYPAK_INTRO = [
    'sinai' => [
        'title' => 'SinAI — 纯 NumPy 手写的 PyTorch 风格神经网络框架',
        'summary' => '不依赖 PyTorch / TensorFlow / JAX / autograd，连反向传播、注意力、损失函数与优化器都从零手写，只用到 NumPy 的矩阵乘法与随机数；可选 CuPy（CUDA 12）切到 GPU。框架之上还带字符级对话模型、知识库检索、思维链推理与 OpenAI 兼容 API。当前版本 <code>0.2.0</code>。',
        'highlights' => [
            '<strong>像 PyTorch 一样搭网络</strong>：<code>Module</code> / <code>Linear</code> / <code>Sequential</code> / <code>ReLU</code> / <code>Tanh</code> / <code>Sigmoid</code>，手写 autograd 与 <code>forward</code> / <code>backward</code> / <code>zero_grad</code>。',
            '<strong>训练组件齐全</strong>：<code>Adam</code> / <code>SGD</code>、<code>MSELoss</code> / <code>CrossEntropyLoss</code> / <code>BCEWithLogitsLoss</code>、<code>DataLoader</code> / <code>Trainer</code>、<code>save_model</code> / <code>load_model</code> / <code>set_seed</code>。',
            '<strong>上层应用内置</strong>：共享主干多任务网络（回归 / 二分类 / 三分类）、字符级 Transformer 对话模型、RAG 知识库 + 自适应推理链、Router / Output Guard、OpenAI 兼容 SSE 流式接口（<code>sinai-chat</code> / <code>sinai-reason</code>）。',
            '<strong>规模可调</strong>：<code>tiny</code> / <code>small</code> / <code>balanced</code> / <code>medium</code> / <code>big</code> / <code>plus</code> / <code>large</code> / <code>70b</code> / <code>72b</code> 预设，推理默认 float64，可选 <code>--device gpu</code>。',
        ],
        'api_table' => [
            ['模块', 'API', '说明'],
            ['网络层', 'Module · Linear · Sequential · ReLU · Tanh · Sigmoid', 'PyTorch 风格积木，手写 forward / backward'],
            ['损失函数', 'MSELoss · CrossEntropyLoss · BCEWithLogitsLoss', '手写损失与梯度'],
            ['优化器', 'Adam · SGD', '手写参数更新与动量'],
            ['数据与训练', 'DataLoader · make_datasets · Trainer', '批处理、数据集划分与训练循环'],
            ['工具', 'save_model · load_model · set_seed · sigmoid · softmax', '.npz 权重存取与可复现随机种子'],
            ['封装模型', 'MultiTaskNet', '共享主干的回归 / 二分类 / 三分类多任务网络'],
        ],
    ],
];

// 全部控制台命令一览（pip 安装后可用），键为规范化包名
$PYPAK_COMMANDS = [
    'sinai' => [
        ['cmd' => 'sinai', 'source' => 'chat.py', 'usage' => 'train · ask · reason · talk · window', 'desc' => '主入口：训练 / 单句问答 / 思维链推理 / 交互对话'],
        ['cmd' => 'sinai-api', 'source' => 'api_server.py', 'usage' => '--port 8000 · --host · --token · --device gpu · --no-web', 'desc' => 'OpenAI 兼容 HTTP 服务（含 SSE 流式与 Web 后台）'],
        ['cmd' => 'sinai-gui', 'source' => 'chat_window.py', 'usage' => '--model · --temperature · --context-turns · --engine · --device gpu', 'desc' => '终端交互式对话窗口（多轮上下文 + 斜杠命令，非图形界面）'],
        ['cmd' => 'sinai-run', 'source' => 'run.py', 'usage' => 'train · eval · demo', 'desc' => '共享主干多任务网络：训练 / 评估 / 预测样例'],
        ['cmd' => 'sinai-distill', 'source' => 'distill.py', 'usage' => '--count · --topic · --dry-run · --apply · --apply-only', 'desc' => '蒸馏生成中文问答对，扩充知识库'],
        ['cmd' => 'sinai-distill-cot', 'source' => 'distill_cot.py', 'usage' => '--count · --topic · --effort low|high|max · --dry-run', 'desc' => '蒸馏 DeepSeek 思考链样本库'],
        ['cmd' => 'sinai-plot', 'source' => 'plot_training.py', 'usage' => '--data · --out · --window · --title', 'desc' => '从训练断点生成 Loss / PPL 曲线（单文件 HTML）'],
        ['cmd' => 'sinai-prepare-crosswoz', 'source' => 'prepare_crosswoz.py', 'usage' => '--max-pairs', 'desc' => '预处理 CrossWOZ 原始对话，重建语料与知识库'],
    ],
];

// 子命令与参数细节（按包名）
$PYPAK_COMMAND_DETAILS = [
    'sinai' => [
        'sinai train' => '--preset plus · --steps 1000 · --lr 0.003 · --batch-size 16 · --seq-len 48 · --device gpu · --resume <断点> · --save-every 100 · --output <路径>',
        'sinai ask' => '"问题" [--temperature 0.8] [--max-new 30] [--device gpu]',
        'sinai reason' => '"问题" [--no-web] [--show-trace] [--monologue] [--engine deep|classic]',
        'sinai talk / window' => '[--context-turns 20] [--no-context] [--engine deep|classic]',
        'sinai-api' => '[--port 8000] [--host 127.0.0.1] [--token <密钥>] [--cors-origin <域>] [--device cpu|gpu]',
        'sinai-run' => 'train [--epochs 60 --batch-size 64 --lr 0.01 --optimizer adam|sgd --hidden 96] · eval · demo [--count 5]',
    ],
    'slash' => [
        '/help · /history · /clear · /compact · /context' => '查看帮助、历史、清屏、压缩上下文、查看上下文状态',
        '/save · /load · /config · /presets · /reset · /seed' => '保存/加载会话、查看配置、模型预设、重置、随机种子',
        '/reason · /url · /trace · /web on|off · /cot on|off' => '推理、URL 处理、轨迹、自动检索与思考链开关',
        '/engine classic|deep · /quit' => '切换推理引擎、退出窗口',
    ],
    'http' => [
        'GET /v1/models' => '模型列表（sinai-chat / sinai-reason）',
        'POST /v1/chat/completions' => 'OpenAI 兼容对话（支持 stream=true 的 SSE 与 reasoning_content）',
        'POST /v1' => '/v1/chat/completions 别名',
        'GET /health · /api/me · /api/keys · /api/usage' => '健康检查与后台状态接口',
        'POST /api/ask · /api/reason · /api/newkey · /api/revoke' => '简易问答 / 推理 / 密钥管理',
    ],
];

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

// 配套安装 / 卸载脚本（在当前目录创建 .venv 并写安装清单，卸载严格按清单清理）
$originForScripts = rtrim($PYPAK_PUBLIC_ORIGIN, '/') . '/pypak/tools';
$PYPAK_SCRIPTS = [
    'windows' => [
        'label' => 'Windows PowerShell',
        'lang' => 'powershell',
        'install' => 'Invoke-WebRequest ' . $originForScripts . '/install.ps1 -OutFile install.ps1; powershell -ExecutionPolicy Bypass -File .\install.ps1',
        'uninstall' => 'Invoke-WebRequest ' . $originForScripts . '/uninstall.ps1 -OutFile uninstall.ps1; powershell -ExecutionPolicy Bypass -File .\uninstall.ps1',
        'files' => ['tools/install.ps1', 'tools/uninstall.ps1'],
    ],
    'bash' => [
        'label' => 'Linux / macOS / Git Bash',
        'lang' => 'bash',
        'install' => 'curl -fsSL ' . $originForScripts . '/install.sh -o install.sh && bash install.sh',
        'uninstall' => 'curl -fsSL ' . $originForScripts . '/uninstall.sh -o uninstall.sh && bash uninstall.sh',
        'files' => ['tools/install.sh', 'tools/uninstall.sh'],
    ],
];
