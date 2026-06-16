"""
===============================================================================
  XGBoost 完整学习代码 —— 从数据到模型部署全流程
  Comprehensive XGBoost Tutorial: from data to deployment
===============================================================================
  本代码覆盖：
    1. 数据生成 / 加载 (Generate / Load Data)
    2. 数据探索与预处理 (EDA & Preprocessing)
    3. 训练 / 测试集划分 (Train/Test Split)
    4. XGBoost 模型训练 (Model Training)
    5. 模型评估 (Evaluation: 准确率、混淆矩阵、ROC-AUC)
    6. 特征重要性分析 (Feature Importance)
    7. 超参数调优 (Hyperparameter Tuning: GridSearchCV / RandomizedSearchCV)
    8. 模型保存与加载 (Save & Load Model)
    9. 对新数据进行预测 (Predict on New Data)
===============================================================================
"""

# =============================================================================
# 第0步：导入所需库  (Import Required Libraries)
# =============================================================================
import numpy as np                      # NumPy: 数值计算，数组操作
import pandas as pd                     # Pandas: 数据处理，表格操作
import matplotlib.pyplot as plt         # Matplotlib: 基础绘图
import seaborn as sns                   # Seaborn: 统计可视化 (基于matplotlib)

from sklearn.model_selection import (
    train_test_split,                   # 划分训练集 / 测试集
    GridSearchCV,                       # 网格搜索：穷举所有参数组合
    RandomizedSearchCV,                 # 随机搜索：随机采样参数组合
    cross_val_score,                    # 交叉验证评分
)

from sklearn.metrics import (
    accuracy_score,                     # 准确率
    classification_report,              # 分类报告 (精确率 / 召回率 / F1)
    confusion_matrix,                   # 混淆矩阵
    roc_auc_score,                      # ROC-AUC 值
    roc_curve,                          # ROC 曲线数据
    mean_squared_error,                 # 均方误差 (回归用)
    r2_score,                           # R² 决定系数 (回归用)
)

import xgboost as xgb                   # XGBoost: 梯度提升树库 (核心!)

import warnings
warnings.filterwarnings("ignore")       # 忽略警告信息，保持输出整洁

# 设置中文字体支持 (如果系统有中文字体的话)
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False  # 正常显示负号

# 设置 stdout 编码为 utf-8，解决 Windows GBK 终端无法显示 emoji 的问题
import sys
import io
if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

print("=" * 60)
print("[OK] 所有库导入成功！")
print("   XGBoost 版本:", xgb.__version__)
print("   Scikit-learn 版本:", __import__("sklearn").__version__)
print("=" * 60)


# =============================================================================
# 第1步：准备数据  (Prepare Data)
# =============================================================================
# ---------------------------------------------------------------------------
# 场景 A：使用内置数据集（适合初学者快速上手）
# ---------------------------------------------------------------------------
print("\n" + "#" * 60)
print("# 第1步：准备数据")
print("#" * 60)

# --- 使用 sklearn 内置的鸢尾花 (Iris) 数据集做分类 ---
from sklearn.datasets import load_iris, load_diabetes, make_classification

# 加载鸢尾花数据集（3分类任务）
iris = load_iris()

# iris 是一个类字典对象，包含:
#   .data      -> 特征矩阵 (150行 x 4列)
#   .target    -> 标签向量 (0, 1, 2)
#   .feature_names -> 特征名称列表
#   .target_names  -> 类别名称列表
#   .DESCR     -> 数据集的详细描述

X = iris.data                         # 特征矩阵 (Feature Matrix)
y = iris.target                       # 目标标签 (Target Labels)
feature_names = iris.feature_names     # 特征名称列表
target_names = iris.target_names       # 类别名称列表

# 转为 DataFrame 方便查看
df_iris = pd.DataFrame(X, columns=feature_names)
df_iris["target"] = y
df_iris["target_name"] = df_iris["target"].map(
    {i: name for i, name in enumerate(target_names)}
)

print("\n[Data] 数据集概览 (Iris Dataset Overview):")
print(f"   样本数 (Samples):      {X.shape[0]}")
print(f"   特征数 (Features):     {X.shape[1]}")
print(f"   类别数 (Classes):      {len(target_names)}")
print(f"   类别名称 (Classes):    {target_names}")
print(f"   特征名称 (Features):   {feature_names}")
print("\n前 5 行数据 (First 5 rows):")
print(df_iris.head())


# ---------------------------------------------------------------------------
# 场景 B：使用自己的 CSV 数据（取消下方注释即可用）
# ---------------------------------------------------------------------------
"""
# 如果你有自己的 CSV 数据文件，用这行代码加载:
# df = pd.read_csv("your_data.csv")

# 假设标签列名叫 "label"，其他列全部是特征:
# X = df.drop(columns=["label"]).values          # 特征矩阵
# y = df["label"].values                         # 标签向量
# feature_names = df.drop(columns=["label"]).columns.tolist()  # 特征名列表
"""

# ---------------------------------------------------------------------------
# 场景 C：生成模拟数据（适合练手回归任务）
# ---------------------------------------------------------------------------
"""
# 生成一个回归任务的模拟数据集:
# X_reg, y_reg = make_regression(
#     n_samples=1000,     # 1000 个样本
#     n_features=20,      # 20 个特征
#     noise=0.1,          # 噪声水平
#     random_state=42     # 随机种子，保证可重复
# )
# 或使用 sklearn 的糖尿病数据集:
# diabetes = load_diabetes()
# X_reg, y_reg = diabetes.data, diabetes.target
"""


# =============================================================================
# 第2步：数据探索与预处理  (EDA & Preprocessing)
# =============================================================================
print("\n" + "#" * 60)
print("# 第2步：数据探索与预处理")
print("#" * 60)

# --- 2.1 检查缺失值 ---
print("\n[EDA] 缺失值检查 (Missing Values Check):")
missing = df_iris.isnull().sum()
print(missing)

# 如果存在缺失值，常见处理方式:
#   - 删除含缺失值的行:  df.dropna(inplace=True)
#   - 用均值填充:        df.fillna(df.mean(), inplace=True)
#   - 用中位数填充:      df.fillna(df.median(), inplace=True)
#   - 用众数填充 (类别变量): df.fillna(df.mode().iloc[0], inplace=True)

# --- 2.2 数据分布可视化 ---
print("\n[Plot] 生成特征分布图...")
fig, axes = plt.subplots(2, 2, figsize=(10, 8))   # 创建 2x2 子图
fig.suptitle("特征分布 (Feature Distributions)", fontsize=14)

for i, (ax, col) in enumerate(zip(axes.flatten(), feature_names)):
    # 按类别画出每个特征的值分布
    for cls in range(len(target_names)):
        subset = df_iris[df_iris["target"] == cls]
        ax.hist(
            subset[col],
            bins=15,
            alpha=0.6,                              # 透明度
            label=target_names[cls],
        )
    ax.set_title(col)
    ax.legend()

plt.tight_layout()
plt.savefig("xgboost_feature_distributions.png", dpi=150)
print("   [OK] 分布图已保存为 xgboost_feature_distributions.png")
# plt.show()       # 取消注释以显示图形（在 Jupyter 中会自动显示）

# --- 2.3 特征相关性热图 ---
print("\n[Plot] 生成特征相关性热图...")
plt.figure(figsize=(6, 5))
corr_matrix = df_iris.iloc[:, :-2].corr()           # 只对数值特征计算相关系数
sns.heatmap(
    corr_matrix,
    annot=True,                                      # 在格子中显示数值
    cmap="coolwarm",                                 # 颜色映射
    fmt=".2f",                                       # 数值格式
    square=True,                                     # 正方形格子
)
plt.title("特征相关性热图 (Feature Correlation Heatmap)")
plt.savefig("xgboost_correlation_heatmap.png", dpi=150)
print("   [OK] 热图已保存为 xgboost_correlation_heatmap.png")

# --- 2.4 标签平衡性检查 ---
print("\n[EDA] 标签类别分布 (Class Distribution):")
class_counts = df_iris["target"].value_counts().sort_index()
for cls_id, count in zip(class_counts.index, class_counts.values):
    print(f"   {target_names[cls_id]} (标签={cls_id}): {count} 个样本 ({count/len(y)*100:.1f}%)")

# 如果类别不平衡，可考虑:
#   - 上采样 (Oversampling): SMOTE, RandomOverSampler
#   - 下采样 (Undersampling): RandomUnderSampler
#   - XGBoost 自带参数: scale_pos_weight (二分类) / sample_weight (样本权重)


# =============================================================================
# 第3步：划分训练集和测试集  (Train/Test Split)
# =============================================================================
print("\n" + "#" * 60)
print("# 第3步：划分训练集和测试集")
print("#" * 60)

# train_test_split 参数说明:
#   test_size=0.2  -> 20% 的数据作为测试集
#   random_state=42 -> 随机种子，保证每次运行划分结果一致
#   stratify=y     -> 按 y 的类别比例分层采样（保持训练/测试集中类别比例一致）
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,          # 测试集占 20%
    random_state=42,        # 随机种子，可改为任意整数
    stratify=y,             # 分层采样（分类问题推荐使用）
)

print(f"\n[Split] 数据划分结果 (Split Result):")
print(f"   训练集 (Train set):   {X_train.shape[0]} 个样本")
print(f"   测试集 (Test set):    {X_test.shape[0]} 个样本")
print(f"   特征维度 (Features):  {X_train.shape[1]}")


# =============================================================================
# 第4步：训练 XGBoost 模型  (Train XGBoost Model)
# =============================================================================
print("\n" + "#" * 60)
print("# 第4步：训练 XGBoost 模型")
print("#" * 60)

# ---------------------------------------------------------------------------
# 方式 A：使用 XGBoost 原生 API (xgb.train)
#   优点: 支持更多高级功能（自定义目标函数、评估指标等）
# ---------------------------------------------------------------------------
print("\n" + "-" * 40)
print("方式 A：使用 XGBoost 原生 API (xgb.train)")
print("-" * 40)

# 将数据转为 XGBoost 内部的 DMatrix 格式
# DMatrix 是 XGBoost 优化的数据格式，训练速度更快
dtrain = xgb.DMatrix(
    X_train,
    label=y_train,
    feature_names=feature_names,     # 赋予特征名称（方便特征重要性展示）
)
dtest = xgb.DMatrix(
    X_test,
    label=y_test,
    feature_names=feature_names,
)

# 设置 XGBoost 参数 (Parameter Dictionary)
# 常用参数详解:
params = {
    # ---------- 核心参数 ----------
    "objective": "multi:softmax",       # 目标函数:
                                        #   'binary:logistic'       -> 二分类
                                        #   'multi:softmax'         -> 多分类 (返回预测类别)
                                        #   'multi:softprob'        -> 多分类 (返回概率)
                                        #   'reg:squarederror'      -> 回归
                                        #   'reg:logistic'          -> 回归 (输出在 [0,1])
    "num_class": 3,                     # 类别数 (多分类必填)
    "eval_metric": "mlogloss",          # 评估指标:
                                        #   'mlogloss'  -> 多分类对数损失
                                        #   'merror'    -> 多分类错误率
                                        #   'auc'       -> AUC (二分类)
                                        #   'rmse'      -> 均方根误差 (回归)
                                        #   'mae'       -> 平均绝对误差 (回归)

    # ---------- 树结构参数 ----------
    "max_depth": 4,                     # 树的最大深度 (默认6)
                                        #   值越大 -> 模型越复杂，易过拟合
                                        #   值越小 -> 模型越简单，可能欠拟合
    "eta": 0.1,                         # 学习率 / 步长 (learning_rate, 默认0.3)
                                        #   值越小 -> 每步贡献越小，需要更多树 (n_rounds更大)
                                        #   常用范围: [0.01, 0.3]
    "subsample": 0.8,                   # 每棵树使用的样本比例 (默认1.0)
                                        #   <1.0 -> 随机采样，减少过拟合
    "colsample_bytree": 0.8,            # 每棵树使用的特征比例 (默认1.0)
                                        #   <1.0 -> 随机选特征，增加多样性

    # ---------- 正则化参数 (防止过拟合) ----------
    "alpha": 0.0,                       # L1 正则化项 (l1_reg)
    "lambda": 1.0,                      # L2 正则化项 (l2_reg, 默认1)
    "gamma": 0.0,                       # 分裂最小损失减少 (min_split_loss)
                                        #   值越大 -> 分裂越保守

    # ---------- 计算参数 ----------
    "nthread": -1,                      # 使用线程数 (-1 = 全部CPU核心)
    "seed": 42,                         # 随机种子，保证可重复
}

# 训练轮数 (Number of Boosting Rounds)
num_round = 100

# 训练模型
#   xgb.train 参数:
#     params       -> 参数字典
#     dtrain       -> 训练数据 (DMatrix)
#     num_boost_round -> 提升轮数（树的数量）
#     evals        -> 评估集列表 [(数据, 名称)]
#     early_stopping_rounds -> 若验证集指标连续 N 轮不提升则提前停止训练
#     verbose_eval -> 每隔多少轮输出一次日志
model_native = xgb.train(
    params=params,
    dtrain=dtrain,
    num_boost_round=num_round,
    evals=[(dtrain, "train"), (dtest, "test")],   # 同时监控训练集和测试集
    early_stopping_rounds=10,                      # 如果测试集指标10轮不提升就停止
    verbose_eval=10,                               # 每10轮输出一次
)

print("\n[OK] 方式 A 训练完成!")
print(f"   最佳迭代轮数 (Best Iteration): {model_native.best_iteration + 1}")
print(f"   最佳分数 (Best Score):          {model_native.best_score:.4f}")


# ---------------------------------------------------------------------------
# 方式 B：使用 Scikit-learn API (XGBClassifier / XGBRegressor)
#   优点: 与 sklearn 生态系统无缝集成（Pipeline, GridSearchCV 等）
# ---------------------------------------------------------------------------
print("\n" + "-" * 40)
print("方式 B：使用 Scikit-learn API (XGBClassifier)")
print("-" * 40)

# 创建 XGBoost 分类器对象
#   这里用 sklearn 风格的接口，参数名略有不同（下划线代替点）
model_sklearn = xgb.XGBClassifier(
    # ---- 核心参数 ----
    objective="multi:softmax",          # 目标函数
    n_estimators=100,                   # 树的数量 (等价于 num_boost_round)
    learning_rate=0.1,                  # 学习率 (等价于 eta)
    max_depth=4,                        # 树的最大深度
    num_class=3,                        # 类别数 (多分类)

    # ---- 防止过拟合 ----
    subsample=0.8,                      # 样本采样比例
    colsample_bytree=0.8,               # 特征采样比例
    reg_alpha=0.0,                      # L1 正则化
    reg_lambda=1.0,                     # L2 正则化
    gamma=0.0,                          # 最小分裂损失

    # ---- 早停与评估 ----
    early_stopping_rounds=10,           # 早停轮数
    eval_metric="mlogloss",             # 评估指标

    # ---- 计算 ----
    n_jobs=-1,                          # 使用全部 CPU 核心
    random_state=42,                    # 随机种子
    verbosity=1,                        # 日志详细程度 (0=静默, 1=警告, 2=信息, 3=调试)
)

# 训练模型 —— sklearn 风格的 fit() 方法
#   eval_set: 监控的验证集列表
#   verbose: 是否输出训练过程
model_sklearn.fit(
    X_train,
    y_train,
    eval_set=[(X_train, y_train), (X_test, y_test)],  # 监控验证集
    verbose=10,                                        # 每10轮输出一次
)

print("\n[OK] 方式 B 训练完成!")
# 检查是否触发了早停
if hasattr(model_sklearn, "best_iteration"):
    print(f"   最佳迭代轮数 (Best Iteration): {model_sklearn.best_iteration + 1}")


# =============================================================================
# 第5步：模型评估  (Model Evaluation)
# =============================================================================
print("\n" + "#" * 60)
print("# 第5步：模型评估")
print("#" * 60)

# --- 5.1 在测试集上预测 ---
# predict() 返回预测的类别标签 (0, 1, 2)
y_pred_sklearn = model_sklearn.predict(X_test)

# predict_proba() 返回每个类别的预测概率
#   形状: (样本数, 类别数)，每行和为 1
y_pred_proba_sklearn = model_sklearn.predict_proba(X_test)

print(f"\n[Eval] 测试集预测概率 (前5个样本):")
print(pd.DataFrame(
    y_pred_proba_sklearn[:5],
    columns=[f"P({name})" for name in target_names]
).round(4))

# --- 5.2 准确率 (Accuracy) ---
accuracy = accuracy_score(y_test, y_pred_sklearn)
print(f"\n[Eval] 准确率 (Accuracy): {accuracy:.4f}  ({accuracy*100:.2f}%)")

# --- 5.3 分类报告 (Precision / Recall / F1) ---
print(f"\n[Eval] 分类报告 (Classification Report):")
print(classification_report(
    y_test,
    y_pred_sklearn,
    target_names=target_names,
    digits=4,                           # 保留4位小数
))

# --- 5.4 混淆矩阵 (Confusion Matrix) ---
# 混淆矩阵说明:
#               预测为0  预测为1  预测为2
#   实际为0      TN       FP       FP
#   实际为1      FN       TP       FP
#   实际为2      FN       FN       TP
#   对角线 = 预测正确的数量

cm = confusion_matrix(y_test, y_pred_sklearn)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,                         # 格子中显示数字
    fmt="d",                            # 整数格式
    cmap="Blues",                       # 蓝色颜色映射
    xticklabels=target_names,           # X轴标签 = 预测类别
    yticklabels=target_names,           # Y轴标签 = 实际类别
)
plt.xlabel("预测类别 (Predicted)")
plt.ylabel("实际类别 (Actual)")
plt.title(f"混淆矩阵 (Confusion Matrix)\n准确率 = {accuracy:.4f}")
plt.savefig("xgboost_confusion_matrix.png", dpi=150)
print("\n[OK] 混淆矩阵图已保存为 xgboost_confusion_matrix.png")

# --- 5.5 训练过程可视化 (学习曲线) ---
# 从训练历史中提取评估指标
results = model_sklearn.evals_result()
# results 结构:
#   results["validation_0"] = {"mlogloss": [...]}    <- 训练集
#   results["validation_1"] = {"mlogloss": [...]}    <- 测试集

train_metric = results["validation_0"]["mlogloss"]
test_metric = results["validation_1"]["mlogloss"]
epochs = range(1, len(train_metric) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs, train_metric, "b-", label="训练集 (Train)", linewidth=2)
plt.plot(epochs, test_metric, "r-", label="测试集 (Test)", linewidth=2)
plt.axvline(
    x=model_sklearn.best_iteration + 1,
    color="g",
    linestyle="--",
    alpha=0.7,
    label=f"最佳轮数 (Best) = {model_sklearn.best_iteration + 1}",
)
plt.xlabel("迭代轮数 (Boosting Rounds)")
plt.ylabel("对数损失 (mlogloss)")
plt.title("XGBoost 学习曲线 (Learning Curve)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("xgboost_learning_curve.png", dpi=150)
print("[OK] 学习曲线已保存为 xgboost_learning_curve.png")

# 判断是否过拟合:
print("\n[Check] 过拟合检查 (Overfitting Check):")
print(f"   训练集最终损失: {train_metric[-1]:.4f}")
print(f"   测试集最终损失: {test_metric[-1]:.4f}")
gap = abs(train_metric[-1] - test_metric[-1])
if gap < 0.1:
    print(f"   [OK] 差距较小 ({gap:.4f})，模型拟合合理")
elif gap < 0.3:
    print(f"   [WARN] 差距中等 ({gap:.4f})，可考虑增加正则化")
else:
    print(f"   [BAD] 差距较大 ({gap:.4f})，模型过拟合，请调整参数")


# =============================================================================
# 第6步：特征重要性分析  (Feature Importance)
# =============================================================================
print("\n" + "#" * 60)
print("# 第6步：特征重要性分析")
print("#" * 60)

# XGBoost 提供三种特征重要性指标:
#   1. "weight"  -> 特征被用作分裂点的次数 (默认)
#   2. "gain"    -> 特征分裂带来的平均信息增益
#   3. "cover"   -> 特征覆盖的样本数（加权）
print("\n[Feat] 特征重要性 (Feature Importance):")

# 获取特征重要性 (返回一个字典: {特征名: 重要性分数})
importance_dict = model_sklearn.get_booster().get_score(importance_type="gain")

# 将所有特征都展示出来（包括重要性为0的）
gain_importance = model_sklearn.feature_importances_
print("   特征重要性 (gain):")
for name, imp in zip(feature_names, gain_importance):
    bar = "#" * int(imp * 50)  # 可视化条
    print(f"   {name:12s} : {imp:.4f}  {bar}")

# 画柱状图
plt.figure(figsize=(8, 5))
importance_df = pd.DataFrame(
    {"feature": feature_names, "importance": gain_importance}
).sort_values("importance", ascending=True)

plt.barh(importance_df["feature"], importance_df["importance"], color="steelblue")
plt.xlabel("重要性分数 (Gain)")
plt.title("XGBoost 特征重要性 (Feature Importance)")
for i, v in enumerate(importance_df["importance"]):
    plt.text(v + 0.005, i, f"{v:.4f}", va="center", fontsize=10)
plt.tight_layout()
plt.savefig("xgboost_feature_importance.png", dpi=150)
print("[OK] 特征重要性图已保存为 xgboost_feature_importance.png")


# =============================================================================
# 第7步：交叉验证  (Cross Validation)
# =============================================================================
print("\n" + "#" * 60)
print("# 第7步：交叉验证 (Cross Validation)")
print("#" * 60)

# 交叉验证说明:
#   将数据分成 K 份，每次用 K-1 份训练、1 份验证，循环 K 次
#   K 通常取 5 或 10
#   结果比单次划分更稳定、更可靠

cv_scores = cross_val_score(
    model_sklearn.__class__(              # 使用相同的模型类
        objective="multi:softmax",
        n_estimators=num_round,
        learning_rate=0.1,
        max_depth=4,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    ),
    X_train,
    y_train,
    cv=5,                                   # 5 折交叉验证
    scoring="accuracy",                     # 使用准确率作为评分
)

print(f"\n[CV] 5 折交叉验证结果 (5-Fold CV Results):")
print(f"   每折准确率: {cv_scores}")
print(f"   平均准确率: {cv_scores.mean():.4f}  (+-{cv_scores.std():.4f})")

# 使用 XGBoost 内置的交叉验证 (xgb.cv)
print("\n[CV] XGBoost 内置交叉验证 (xgb.cv):")
cv_results = xgb.cv(
    params,
    dtrain,
    num_boost_round=100,
    nfold=5,                                # 5 折
    metrics={"mlogloss"},                   # 监控指标
    early_stopping_rounds=10,               # 早停
    seed=42,
    verbose_eval=20,                        # 每20轮输出
)
print(f"\n[OK] 交叉验证最佳轮数: {cv_results.shape[0]}")
print(f"   测试集最低 mlogloss: {cv_results['test-mlogloss-mean'].min():.4f}")


# =============================================================================
# 第8步：超参数调优  (Hyperparameter Tuning)
# =============================================================================
print("\n" + "#" * 60)
print("# 第8步：超参数调优")
print("#" * 60)

# ---------------------------------------------------------------------------
# 方式 A：网格搜索 (GridSearchCV) —— 穷举所有组合
#   优点: 能找到指定范围内的最优组合
#   缺点: 组合数随参数个数指数增长，计算量大
# ---------------------------------------------------------------------------
print("\n" + "-" * 40)
print("方式 A：网格搜索 (GridSearchCV)")
print("-" * 40)
print("   (为节省时间，这里只演示小范围搜索，真实场景可扩大范围)")
print("-" * 40)

# 定义要搜索的参数网格
#   param_grid 是一个字典，键 = 参数名，值 = 要尝试的取值列表
param_grid = {
    "max_depth": [3, 4, 5],              # 树深度: 3种取值
    "learning_rate": [0.05, 0.1],        # 学习率: 2种取值
    "n_estimators": [50, 100],           # 树数量: 2种取值
    # "subsample": [0.7, 0.8, 1.0],       # (取消注释可增加搜索范围)
    # "colsample_bytree": [0.7, 0.8, 1.0],
    # "min_child_weight": [1, 3, 5],      # 叶子节点最小样本权重和
    # "gamma": [0, 0.1, 0.2],
}

# 创建基础模型
xgb_base = xgb.XGBClassifier(
    objective="multi:softmax",
    num_class=3,
    random_state=42,
    n_jobs=-1,
    verbosity=0,
    use_label_encoder=False,             # (关闭标签编码器警告)
)

# 创建网格搜索对象
#   param_grid:  要搜索的参数网格
#   cv:          交叉验证折数
#   scoring:     评分指标
#   n_jobs:      并行数 (-1=全部核心)
#   verbose:     输出详细程度
grid_search = GridSearchCV(
    estimator=xgb_base,
    param_grid=param_grid,
    cv=3,                               # 3 折交叉验证 (为节省时间)
    scoring="accuracy",
    n_jobs=-1,
    verbose=1,
)

# 执行搜索 (注意: 这里组合数 = 3x2x2 = 12 种，每种3折 = 36次训练)
print("\n[GridSearch] 开始网格搜索 (Grid Search)...")
grid_search.fit(X_train, y_train)

print(f"\n[OK] 网格搜索完成!")
print(f"   最优参数 (Best Params):     {grid_search.best_params_}")
print(f"   最优交叉验证得分: {grid_search.best_score_:.4f}")

# 用最优参数的模型预测测试集
y_pred_grid = grid_search.best_estimator_.predict(X_test)
grid_test_acc = accuracy_score(y_test, y_pred_grid)
print(f"   测试集准确率 (Test Accuracy): {grid_test_acc:.4f}")


# ---------------------------------------------------------------------------
# 方式 B：随机搜索 (RandomizedSearchCV) —— 随机采样
#   优点: 适合高维参数空间，效率更高
#   缺点: 不能保证找到全局最优
# ---------------------------------------------------------------------------
print("\n" + "-" * 40)
print("方式 B：随机搜索 (RandomizedSearchCV)")
print("-" * 40)

# 定义参数分布（范围可以更大）
param_dist = {
    "max_depth": [3, 4, 5, 6, 7],
    "learning_rate": [0.01, 0.05, 0.1, 0.15, 0.2],
    "n_estimators": [50, 100, 150, 200],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "min_child_weight": [1, 3, 5, 7],
    "gamma": [0, 0.1, 0.2, 0.3],
}

random_search = RandomizedSearchCV(
    estimator=xgb.XGBClassifier(
        objective="multi:softmax",
        num_class=3,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    ),
    param_distributions=param_dist,
    n_iter=20,                          # 随机采样 20 组参数 (不是全部组合!)
    cv=3,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1,
    random_state=42,
)

print("\n[RandomSearch] 开始随机搜索 (Random Search)...")
random_search.fit(X_train, y_train)

print(f"\n[OK] 随机搜索完成!")
print(f"   最优参数 (Best Params):     {random_search.best_params_}")
print(f"   最优交叉验证得分: {random_search.best_score_:.4f}")

# 用最优参数的模型预测测试集
y_pred_random = random_search.best_estimator_.predict(X_test)
random_test_acc = accuracy_score(y_test, y_pred_random)
print(f"   测试集准确率 (Test Accuracy): {random_test_acc:.4f}")

# 使用调优后的最佳模型
best_model = random_search.best_estimator_
print(f"\n[Best] 最终使用的最佳模型参数:")
for param, value in best_model.get_params().items():
    print(f"   {param}: {value}")


# =============================================================================
# 第9步：模型保存与加载  (Save & Load Model)
# =============================================================================
print("\n" + "#" * 60)
print("# 第9步：模型保存与加载")
print("#" * 60)

# --- 9.1 保存 sklearn 风格的模型 (推荐: 使用 joblib) ---
import joblib

MODEL_PATH = "xgboost_best_model.pkl"

# joblib.dump(模型, 文件路径)
#   保存后加载时无需重新训练
joblib.dump(best_model, MODEL_PATH)
print(f"\n[Save] 模型已保存为: {MODEL_PATH}   (大小: {__import__('os').path.getsize(MODEL_PATH)/1024:.1f} KB)")

# --- 9.2 保存 XGBoost 原生模型 (.json 或 .model 格式) ---
# 原生格式可以跨语言加载 (Python / R / Java / C++ 等)
best_model.get_booster().save_model("xgboost_best_model.json")
print(f"[Save] 模型已保存为: xgboost_best_model.json   (通用格式)")

# --- 9.3 加载模型 ---
print(f"\n[Load] 加载模型...")
loaded_model = joblib.load(MODEL_PATH)
print(f"   加载完成! 模型类型: {type(loaded_model).__name__}")

# 验证加载的模型与原始模型预测一致
y_pred_loaded = loaded_model.predict(X_test)
pred_match = np.array_equal(y_pred_loaded, best_model.predict(X_test))
print(f"   加载后预测一致性验证: {'[OK] 通过' if pred_match else '[FAIL] 不通过'}")


# =============================================================================
# 第10步：对新数据进行预测  (Predict on New Data)
# =============================================================================
print("\n" + "#" * 60)
print("# 第10步：对新数据进行预测")
print("#" * 60)

# 模拟一些新的未知数据
#   Iris 数据集有4个特征: [sepal_length, sepal_width, petal_length, petal_width]
new_samples = np.array([
    [5.1, 3.5, 1.4, 0.2],   # 看起来像 Setosa
    [6.2, 2.9, 4.3, 1.3],   # 看起来像 Versicolor
    [7.3, 3.0, 6.3, 2.5],   # 看起来像 Virginica
    [5.5, 2.5, 4.0, 1.2],   # 不确定
])

# 进行预测
new_preds = best_model.predict(new_samples)
new_probas = best_model.predict_proba(new_samples)

print(f"\n[Predict] 新数据预测结果 (Predictions for New Samples):")
print(f"{'样本':>6s} | {'预测类别':>8s} | {'名称':>10s} |  各类别概率")
print("-" * 65)
for i, (pred, proba) in enumerate(zip(new_preds, new_probas)):
    proba_str = "  ".join(
        [f"{target_names[c]}={proba[c]:.3f}" for c in range(len(target_names))]
    )
    print(f"{i+1:>6d} | {pred:>8d} | {target_names[pred]:>10s} |   {proba_str}")


# =============================================================================
# 额外补充：XGBoost 回归任务示例  (Regression Example)
# =============================================================================
print("\n" + "#" * 60)
print("# 附录：XGBoost 回归任务示例")
print("#" * 60)
print("   (如果您的任务是回归预测，参考此部分)")
print("#" * 60)

# 加载糖尿病数据集 (回归任务)
diabetes = load_diabetes()
X_reg, y_reg = diabetes.data, diabetes.feature_names
y_reg_data = diabetes.target

# 划分训练/测试集
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg, y_reg_data, test_size=0.2, random_state=42
)

# 创建 XGBoost 回归器
model_reg = xgb.XGBRegressor(
    objective="reg:squarederror",       # 回归任务的目标函数
    n_estimators=100,
    learning_rate=0.1,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
)

# 训练回归模型
model_reg.fit(
    Xr_train, yr_train,
    eval_set=[(Xr_train, yr_train), (Xr_test, yr_test)],
    verbose=False,
)

# 预测与评估
yr_pred = model_reg.predict(Xr_test)
rmse = np.sqrt(mean_squared_error(yr_test, yr_pred))
r2 = r2_score(yr_test, yr_pred)

print(f"\n[Reg] 回归模型评估 (Regression Evaluation):")
print(f"   RMSE (均方根误差): {rmse:.4f}")
print(f"   R2  (决定系数):    {r2:.4f}")
print(f"   RMSE 越小越好，R2 越接近 1 越好")

# 画回归预测 vs 真实值散点图
plt.figure(figsize=(6, 5))
plt.scatter(yr_test, yr_pred, alpha=0.6, edgecolors="k")
plt.plot([yr_test.min(), yr_test.max()], [yr_test.min(), yr_test.max()],
         "r--", lw=2, label="完美预测线")
plt.xlabel("真实值 (True Values)")
plt.ylabel("预测值 (Predicted Values)")
plt.title(f"回归预测 vs 真实值 (R2 = {r2:.4f})")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("xgboost_regression.png", dpi=150)
print("[OK] 回归结果图已保存为 xgboost_regression.png")


# =============================================================================
# 总结与快速参考  (Quick Reference Summary)
# =============================================================================
print("\n" + "=" * 60)
print("[Ref] XGBoost 快速参考总结")
print("=" * 60)

quick_ref = """
【XGBoost 常用参数速查】
+----------------------------+--------+------------------------------------+
| 参数                       | 默认值 | 说明                              |
+----------------------------+--------+------------------------------------+
| n_estimators               | 100    | 树的数量 (越大越慢)               |
| learning_rate (eta)        | 0.3    | 学习率 (越小越慢但更准)           |
| max_depth                  | 6      | 树深度 (越大越易过拟合)           |
| subsample                  | 1.0    | 每棵树的采样比例                  |
| colsample_bytree           | 1.0    | 每棵树特征采样比例                |
| alpha (reg_alpha)          | 0      | L1正则化 (越大越稀疏)            |
| lambda (reg_lambda)        | 1      | L2正则化 (越大越平滑)            |
| gamma                      | 0      | 分裂最小损失减少                  |
| min_child_weight           | 1      | 叶子最小权重 (越大越保守)         |
| scale_pos_weight           | 1      | 正样本权重 (应对不平衡)           |
+----------------------------+--------+------------------------------------+

【常用目标函数 (objective)】
  'binary:logistic'       -> 二分类，输出概率
  'multi:softmax'         -> 多分类，输出类别
  'multi:softprob'        -> 多分类，输出概率
  'reg:squarederror'      -> 回归
  'reg:logistic'          -> 回归 (输出在 [0,1])

【调参顺序建议】
  1. 先调 learning_rate + n_estimators (学习率 + 树数)
  2. 再调 max_depth + min_child_weight (树结构)
  3. 然后调 gamma (分裂策略)
  4. 接着调 subsample + colsample_bytree (采样)
  5. 最后调 reg_alpha + reg_lambda (正则化)

【防止过拟合技巧】
  [*] 降低 learning_rate + 增加 n_estimators
  [*] 降低 max_depth
  [*] 增加 min_child_weight、gamma
  [*] 设置 subsample < 1.0, colsample_bytree < 1.0
  [*] 增加 reg_alpha / reg_lambda
  [*] 使用 early_stopping_rounds
"""
print(quick_ref)

print("\n" + "=" * 60)
print("[Done] 恭喜！你已经完成了 XGBoost 的完整学习流程！")
print("=" * 60)
print(f"""
生成的图表文件:
   1. xgboost_feature_distributions.png
   2. xgboost_correlation_heatmap.png
   3. xgboost_confusion_matrix.png
   4. xgboost_learning_curve.png
   5. xgboost_feature_importance.png
   6. xgboost_regression.png

保存的模型文件:
   1. xgboost_best_model.pkl        (joblib 格式)
   2. xgboost_best_model.json       (通用格式)
""")
