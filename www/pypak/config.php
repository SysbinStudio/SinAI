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
