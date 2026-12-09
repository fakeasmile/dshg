涉及 LLM/PLM 的脚本：我负责编写并做静态审查（compile/AST、路径与默认值、schema、小样本 dry-run 检查）。LLM 脚本仍只交付、由用户本人运行；本地 PLM 脚本用户已明确授权我在 `conda activate toxicnew` 下直接执行。若需 LLM，只给正确脚本与前置文件清单。
§
长任务脚本（LLM/PLM 推理等耗时循环）必须加 tqdm 进度条，并保证不刷屏（如 leave=False、mininterval 不小于 1s）——用户的硬性要求。
§
长耗时脚本必须带 tqdm 进度条，且要保证不刷屏（如 leave=False、增大 mininterval）；用户明确称这是硬性要求。
§
凡是耗时长的 Python 脚本（如 PLM 编码/打分类任务）必须加 tqdm 进度条，并且保证进度输出不刷屏（例如 leave=False、限制刷新频率）；用户明确这是硬性要求。
