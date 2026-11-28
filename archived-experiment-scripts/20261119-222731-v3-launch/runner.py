import os, subprocess, sys, json
from pathlib import Path
root=Path('/ssd/xiejinyang/projects/Circuit Transformer')
folder=Path(__file__).resolve().parent
env=dict(os.environ, OMP_NUM_THREADS='4')
(folder/'status.json').write_text(json.dumps({'status':'running'}))
with (folder/'experiment.log').open('w') as log:
    p=subprocess.Popen([sys.executable,'-u',str(root/'scripts/evaluate_four_node_mcts.py'),'--config',str(folder/'config.yaml')], cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    for line in p.stdout:
        print(line,end='',flush=True)
        log.write(line);log.flush()
    code=p.wait()
(folder/'status.json').write_text(json.dumps({'status':'completed' if code==0 else 'failed','exit_code':code}))
if code==0:
    summary=next(folder.glob('*-four_node_mcts/summary.json'))
    s=json.loads(summary.read_text())
    report='\n### 第三版实测结果\n\n结果文件：`'+str(summary.relative_to(root))+'`。\n\n'
    for mode in ('baseline','pair'):
        v=s[mode]
        report+=f"- {mode}：{v['seconds']:.2f} 秒，平均 AND {v['mean_ands']:.5f}，全部等价 {v['all_equivalent']}。\n"
    report+=f"\n相对速度比（原版时间/第三版时间）：{s['speedup']:.3f}；大于 1 才表示更快。\n"
    with (root/'docs/four_node_mcts_experiment.md').open('a') as f:f.write(report)
    print(report,flush=True)
print('实验结束，退出码：',code,flush=True)
sys.exit(code)
