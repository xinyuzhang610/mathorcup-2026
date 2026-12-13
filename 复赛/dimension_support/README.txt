感官输出维度补充验证（2026-12-08）
本目录为论文第3.1节的补充材料，不替代正式实验结果。
说明.pdf：筛选依据、字段清单、实验方法及局限。
experiment_log.txt：本地实际运行日志的输出文本（原路径 tmp/dimension_compare_readonly.log）。
summary.csv：日志 SUMMARY 部分的结构化转录；coverage 为比例，width/MAE 为原量尺分数。
reproduce_dimension_compare.py：根据当次执行代码整理的复现脚本，需依赖原 V3 工程及数据，未独立重新运行该封装版本。
复现方式：在原 V3 依赖环境中运行
python reproduce_dimension_compare.py <autonomous_solution_v3目录>
原 V3 工程包含 common.py、experiment.py、models.py、v1src/、inputs/、reference/v2/partitions.json 及其所需数据；请与原支撑材料一并保留，不要只交此补充包作为完整源程序。
当次实验通过 ChatGPT 辅助编写并执行代码；请队员复核并如实补入 AI 工具使用详情说明。
