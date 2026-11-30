from pathlib import Path
import csv,json,math
R=Path(__file__).resolve().parents[1]
examples=json.loads((R.parents[1]/'工程/data/sample_obs.json').read_bytes())
fields=[]
for hist in range(5):
 for label,scale in [('名义法向力','N'),('切向力','N'),('扫描轴速度×方向','0.005 m/s'),('法向速度','0.005 m/s'),('滤波法向力变化率','5 N/s'),('沿扫描轴腕矩','0.1 N·m'),('沿名义法向腕矩','0.1 N·m')]:
  fields.append((f'接触历史 {hist+1}/5',label,scale))
for label,scale in [('关节位置','rad'),('关节速度','rad/s')]:
 fields.extend(('六轴关节',label+str(i),scale) for i in range(1,7))
for label,scale in [('扫描方向','符号'),('目标轴速','0.005 m/s'),('扫描进度','有效区长'),('参考规划与实测进度差','0.003 m'),('法向偏置','0.005 m'),('积分量','0.003 m'),('前导量','0.003 m'),('基础滤波法向力','N'),('力误差锁存','0/1'),('曲率','50 m⁻¹'),('名义切向对公共法向的投影','无量纲'),('名义法向对公共法向的投影','无量纲'),('当前基准力反馈增益','0.010 m/(s·N)'),('当前进给倍率','无量纲'),('上拍实际力反馈增益','0.010 m/(s·N)'),('上拍实际进给倍率','无量纲'),('阶段编码','阶段序号 / 4'),('剩余控制拍占比','最大拍数'),('平滑扫描速度','0.005 m/s')]:
  fields.append(('任务与控制',label,scale))
fields.extend([('扫描增补','估计斜率','C'),('扫描增补','估计法向滤波力','N'),('扫描增补','上拍施加斜率','C'),('扫描增补','上拍请求残差','无量纲')])
assert len(fields)==70
with (R/'plot_data/observation_example.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['index','group','field','scale_or_unit','episode4_tick156_6k','episode5_tick156_24k'])
 for i,v in enumerate(fields):w.writerow([i,*v,*[examples[m]['obs'][i] for m in ('ppo_6000','ppo_24000')]])
with (R/'plot_data/action_example.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['checkpoint','episode','tick','a','estimated_slope_from_obs66','schedule_b','applied_k','feedforward_component_mm_s'])
 for m,v in examples.items():
  cap=math.tan(math.radians(15));hat=v['obs'][66]*cap;a=v['requested_residual'];b=max(-1,min(1,hat/.05))*math.tan(math.radians(10));k=max(-cap,min(cap,b+a*(cap-b if a>=0 else cap+b)))
  w.writerow([m,v['episode'],v['tick'],a,hat,b,k,k*3])
