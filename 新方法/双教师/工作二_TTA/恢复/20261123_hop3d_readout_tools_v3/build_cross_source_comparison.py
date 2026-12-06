"""Prepare paper-facing cross-source comparison from two sealed experiment summaries."""
import json
from pathlib import Path

BASE=Path(__file__).resolve().parents[2]
EXP=BASE/'实验记录/20261123_hop3d_transfer'
hop=json.loads((EXP/'final_results_a1/reports/final_summary_a1/summary.json').read_text(encoding='utf-8'))
dual=json.loads((BASE/'实验记录/20261109_raw_four_settings/summary_four_settings_attempt1.json').read_text(encoding='utf-8'))
cost=json.loads((EXP/'final_results_a1/reports/final_complete_cost_a1.json').read_text(encoding='utf-8'))
dual_k5=json.loads((BASE/'实验记录/20261108_five_registrations/summary_attempt1/summary.json').read_text(encoding='utf-8'))
need=lambda v,m: None if v else (_ for _ in ()).throw(ValueError(m))
need(hop['status']=='complete' and hop['main_table']['official'] is True,'HOP3D summary incomplete')
rows=[]
for key,label in (('sc200_k1','ScanNet200 1-shot'),('sc200_k5','ScanNet200 5-shot'),
                  ('scpp_k1','ScanNet++ 1-shot'),('scpp_k5','ScanNet++ 5-shot')):
    h=hop['main_table']['values'][key]
    d=dual['settings'][key]['aggregate']
    if d is None:
        need(key=='sc200_k5','unregistered external aggregate')
        metric_map={'base_iou':'base_iou','novel_iou':'novel_iou','hm':'hm','miou':'mean_iou','accuracy':'accuracy'}
        per_reg=[]
        for reg in range(1,6):
            rngs=dual_k5['per_registration_rng'][str(reg)]
            per_reg.append({branch:{metric:sum(rngs[str(seed)][old_branch][old_metric] for seed in (20261106,20261107))/2
                                  for metric,old_metric in metric_map.items()}
                            for branch,old_branch in (('source','source'),('raw','linear'))})
        d={branch:{metric:sum(row[branch][metric] for row in per_reg)/5 for metric in metric_map}
           for branch in ('source','raw')}
        d['delta']={metric:sum(row['raw'][metric]-row['source'][metric] for row in per_reg)/5 for metric in metric_map}
        d['registrations']=5
        d['source_reference']='20261108_five_registrations/summary_attempt1/summary.json linear branch'
    row={'setting':key,'label':label,
         'hop3d':{'source':h['branches']['source'],'readout':h['branches']['raw'],
                   'delta':{metric:value['mean'] for metric,value in h['delta'].items()},
                   'positive_hm_registrations':h['delta']['hm']['positive']},
         'dualteacher':d}
    rows.append(row)
    print(label,'HOP',h['branches']['source']['hm'],h['branches']['raw']['hm'],h['delta']['hm']['mean'])
    print('dual aggregate keys',list(d))
    print('dual',json.dumps(d,ensure_ascii=False))
report={'schema_version':1,'source_models':['HOP3D_same_protocol_reproduction','dualteacher_submitted_unpublished'],
        'rows':rows,'full_cost':cost,
        'historical_paper_hm_is_reference_only':True,
        'not_an_architecture_generalization_claim':True,'new_hop3d_query_evaluation_complete':True}
out=EXP/'双源模型配对结果_20261125.json'
with out.open('x',encoding='utf-8') as stream:json.dump(report,stream,ensure_ascii=False,indent=2)
print(str(out))
