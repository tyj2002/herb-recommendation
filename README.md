# 基于症状分组与处方校准的中药推荐

使用 Python 3.12、NumPy 2.3.5 和 CPU。在解压目录下执行，--data-root 指向课程提供的含 data 和 features 的目录。

    python -m pip install -r requirements.txt
    python reproduce.py --data-root "../Herb_Recommendation_2026"
    python reproduce.py --data-root "../Herb_Recommendation_2026" --fold target_like

第一条预测命令在全量训练数据上生成 submission.csv。第二条命令打印报告中的对照结果。reproduce.py 只输出报告选用的一份结果，参数直接读取 grouped_submit.py 中的 21_blend。

## 复核实验

每次使用一个 --fold 参数。表 1 的连续留出用 block0、block1、block2、block3、block4 的算术平均。药物集合分组留出依次为 recipe0 和 recipe1。按症状选块用 target_like。额外随机分块使用 check178、check920、check360。

uniform_single 表示统一使用单症状参数，uniform_multiple 表示统一使用多症状参数。grouped_uncalibrated 和 grouped_calibrated 分别对应分组未校准和分组并校准。验证时只用拟合侧药物标签训练模型。
