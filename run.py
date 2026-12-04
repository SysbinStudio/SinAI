"""命令行入口：python run.py train / eval / demo"""

import argparse

import numpy as np

from sinai_nn import (
    Adam, BCEWithLogitsLoss, CrossEntropyLoss,
    MSELoss, MultiTaskNet, SGD, Trainer, load_model, save_model, set_seed,
)
from sinai_nn.data import TASK_NAMES
from sinai_nn.paths import project_path

DEFAULT_MODEL = project_path("checkpoints", "best.npz")


def build_model(args):
    model = MultiTaskNet(
        n_features=4,
        head_outputs=(1, 1, 3),
        hidden=args.hidden,
        head_hidden=args.head_hidden,
    )
    losses = [MSELoss(), BCEWithLogitsLoss(), CrossEntropyLoss()]
    return model, losses


def show_predictions(model, datasets, count=5):
    print("\n样例预测")
    print("-" * 64)
    for task_id, (x, y) in enumerate(datasets):
        logits = model.forward(x[:count], task_id)
        pred = np.asarray(Trainer.predict_from_logits(logits, task_id)).reshape(-1)
        truth = np.asarray(y[:count]).reshape(-1)
        print(f"[{TASK_NAMES[task_id]}]")
        for p, t in zip(pred, truth):
            if task_id == 0:
                print(f"  预测 {float(p):+.3f}   真实 {float(t):+.3f}")
            else:
                print(f"  预测 {int(p)}   真实 {int(t)}")
    print("-" * 64)


def print_metrics(trainer, datasets):
    val = trainer.evaluate(datasets)
    print("\n测试集指标")
    print("-" * 64)
    for task_id, result in enumerate(val):
        metric_name = "RMSE" if task_id == 0 else "accuracy"
        print(f"{TASK_NAMES[task_id]:<12} loss={result['loss']:.4f}   "
              f"{metric_name}={result['metric']:.4f}")
    print("-" * 64)
    return val


def command_train(args):
    set_seed(args.seed)
    train_sets, test_sets = make_datasets_safe(args.samples, args.seed)
    model, losses = build_model(args)
    print(model.describe())
    print(f"每任务训练/测试样本数: {len(train_sets[0][0])} / {len(test_sets[0][0])}")

    params = model.parameters()
    if args.optimizer == "adam":
        optimizer = Adam(params, lr=args.lr)
    else:
        optimizer = SGD(params, lr=args.lr, momentum=args.momentum)

    trainer = Trainer(model, losses, optimizer, task_weights=args.weights)
    print("\n开始训练")
    trainer.train(train_sets, test_sets, epochs=args.epochs,
                  batch_size=args.batch_size, log_every=args.log_every)
    save_model(model, args.output)
    print(f"\n最佳模型已保存到 {args.output}")
    print_metrics(trainer, test_sets)
    show_predictions(model, test_sets)


def make_datasets_safe(n_samples, seed):
    from sinai_nn import make_datasets
    return make_datasets(n_samples=n_samples, seed=seed)


def command_eval(args):
    set_seed(args.seed)
    train_sets, test_sets = make_datasets_safe(args.samples, args.seed)
    model, losses = build_model(args)
    load_model(model, args.model)
    trainer = Trainer(model, losses, Adam(model.parameters()))
    print(f"已加载模型: {args.model}")
    print_metrics(trainer, test_sets)


def command_demo(args):
    set_seed(args.seed)
    _, test_sets = make_datasets_safe(args.samples, args.seed)
    model, _ = build_model(args)
    load_model(model, args.model)
    show_predictions(model, test_sets, count=args.count)
    x = test_sets[0][0][:2]
    all_heads = model.forward_all(x)
    print("共享特征经过三个任务头后的原始输出形状:",
          [tuple(head.shape) for head in all_heads])


def main():
    parser = argparse.ArgumentParser(description="纯 NumPy 手写多任务神经网络")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("--samples", type=int, default=1200, help="每个任务的样本数")
        p.add_argument("--seed", type=int, default=42, help="随机种子")
        p.add_argument("--hidden", type=int, default=64, help="共享主干宽度")
        p.add_argument("--head-hidden", type=int, default=32, help="任务头隐藏层宽度")

    p_train = sub.add_parser("train", help="训练并保存最佳模型")
    add_common(p_train)
    p_train.add_argument("--epochs", type=int, default=60)
    p_train.add_argument("--batch-size", type=int, default=64)
    p_train.add_argument("--lr", type=float, default=0.01)
    p_train.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    p_train.add_argument("--momentum", type=float, default=0.9)
    p_train.add_argument("--log-every", type=int, default=5)
    p_train.add_argument("--weights", type=float, nargs=3, default=[1.0, 1.0, 1.0],
                         help="三个任务的损失权重")
    p_train.add_argument("--output", default=DEFAULT_MODEL)
    p_train.set_defaults(func=command_train)

    p_eval = sub.add_parser("eval", help="在测试集上评估已保存的模型")
    add_common(p_eval)
    p_eval.add_argument("--model", default=DEFAULT_MODEL)
    p_eval.set_defaults(func=command_eval)

    p_demo = sub.add_parser("demo", help="查看已保存模型的预测样例")
    add_common(p_demo)
    p_demo.add_argument("--model", default=DEFAULT_MODEL)
    p_demo.add_argument("--count", type=int, default=5)
    p_demo.set_defaults(func=command_demo)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
