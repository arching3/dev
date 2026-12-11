import React, { useEffect, useRef, useState } from 'react';
import LayerExplorer from './LayerExplorer.jsx';

const label = value => value === 'pothole' ? '포트홀' : value === 'normal' ? '정상' : '정답 없음';
const pct = value => Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : '—';
const ms = value => Number.isFinite(value) ? `${value.toFixed(1)} ms` : '—';
const stageLabel = {pending:'대기', loading:'모델 추론', native:'XAI 분석', occlusion:'가림 실험', ready:'완료', partial:'일부 완료', error:'실패', stopped:'중지'};
const tabs = [['saliency','판단 영역'],['weights','Weight map'],['layers','레이어 흐름'],['occlusion','가림 실험']];

function ComparePanel({ slot, modelId, onChange, models, entries, tab, layerKind, progress }) {
  const entry = entries.find(item => item.model.id === modelId);
  const prediction = entry?.prediction;
  return <section className="arena-panel" aria-label={`${slot} 비교 결과`}>
    <div className="arena-panel-header"><span className="arena-letter">{slot}</span><label htmlFor={`model-${slot}`}>{slot} 모델</label><select id={`model-${slot}`} value={modelId} onChange={e => onChange(e.target.value)}>{models.map(model => <option key={model.id} value={model.id}>{model.name} · {model.id}</option>)}</select></div>
    <div className="arena-prediction"><span className={`verdict ${prediction?.pred_class || ''}`}>{prediction ? label(prediction.pred_class) : stageLabel[entry?.status] || '대기'}</span><div><span>정상 확률</span><strong>{pct(prediction?.probabilities?.normal)}</strong></div><div><span>포트홀 확률</span><strong>{pct(prediction?.probabilities?.pothole)}</strong></div><div><span>모델 추론</span><strong>{ms(prediction?.timing?.inference_ms)}</strong></div></div>
    {prediction && <img className="arena-prediction-image" src={prediction.annotated_image} alt={`${slot} 예측 이미지`} />}
    {entry?.errors?.map((error, i) => <p className="alert" role="alert" key={i}>{error}</p>)}
    {!['ready','error','partial','stopped'].includes(entry?.status) && <div className="inline-loading" role="status"><span className="spinner" />{stageLabel[entry?.status]}</div>}
    {tab === 'saliency' && (entry?.native?.maps || []).map((view,i) => <figure className="arena-figure" key={i}><figcaption>{view.name}</figcaption><img src={view.image} alt={`${slot} ${view.name}`} /></figure>)}
    {tab === 'weights' && (entry?.native?.weight_maps || []).map((view,i) => <figure className="arena-figure" key={i}><figcaption>{view.name}</figcaption><div className="weight-image"><img src={view.image} alt={`${slot} ${view.name}`} /></div><p>{view.description}</p></figure>)}
    {tab === 'layers' && <LayerExplorer maps={entry?.native?.layer_maps || []} kind={layerKind} progress={progress} />}
    {tab === 'occlusion' && (entry?.occlusion?.maps || []).map((view,i) => <figure className="arena-figure" key={i}><figcaption>가림 실험 · {entry.occlusion.evaluations ?? '—'}개 영역</figcaption><img src={view.image} alt={`${slot} 가림 실험`} /><p><strong className="occlusion-positive">빨강: 포트홀 판단을 강화한 단서</strong><br />가리면 포트홀 확률이 내려갑니다.</p><p><strong className="occlusion-negative">파랑: 포트홀 판단을 약화한 단서</strong><br />가리면 포트홀 확률이 올라갑니다.</p><p>두 색 모두 판단에 영향을 준 영역입니다. 각 이미지 안에서 색이 진할수록 확률 변화가 큽니다. 모델 간 색 농도는 직접 비교하지 않습니다.</p></figure>)}
    {prediction && entry?.status === 'ready' && tab === 'saliency' && !entry.native?.maps?.length && <p className="notice">이 모델의 판단 영역 시각화가 없습니다.</p>}
    {prediction && entry?.status === 'ready' && tab === 'weights' && !entry.native?.weight_maps?.length && <p className="notice">이 모델의 가중치 시각화가 없습니다.</p>}
  </section>;
}

export default function Arena({ models: initialModels, image, request, onBack }) {
  const models = useRef(initialModels).current;
  const [entries, setEntries] = useState(() => models.map(model => ({model, status:'pending', errors:[]})));
  const [running, setRunning] = useState(true), [stopRequested,setStopRequested] = useState(false);
  const [a,setA] = useState(models[0]?.id || ''), [b,setB] = useState(models[1]?.id || models[0]?.id || '');
  const [tab,setTab] = useState('saliency'), [layerKind,setLayerKind] = useState('activation'), [progress,setProgress] = useState(0);
  const stop = useRef(false), alive = useRef(true), started = useRef(false);
  const update = (id, patch) => { if (alive.current) setEntries(previous => previous.map(item => item.model.id === id ? {...item,...patch} : item)); };
  useEffect(() => {
    alive.current = true;
    if (started.current) return;
    started.current = true;
    (async () => {
      for (const model of models) {
        if (stop.current) break;
        const body = {model_id:model.id, image_id:image.id};
        const errors = [];
        let checkpointVersion;
        update(model.id, {status:'loading'});
        try {
          const prediction = await request('/api/infer', body);
          checkpointVersion = prediction.checkpoint_version;
          update(model.id, {prediction});
        } catch (error) {update(model.id, {status:'error',errors:[error.message]}); continue;}
        for (const method of ['native','occlusion']) {
          if (stop.current) break;
          update(model.id, {status:method});
          try {
            const result = await request('/api/explain', {...body,method,target_class:1,checkpoint_version:checkpointVersion});
            update(model.id, {[method]:result});
          } catch (error) {errors.push(`${method === 'native' ? 'XAI' : '가림 실험'}: ${error.message}`);}
        }
        update(model.id, {status:stop.current ? 'stopped' : errors.length ? 'partial' : 'ready', errors});
      }
      if (alive.current) {
        setEntries(previous => previous.map(item => item.status === 'pending' ? {...item,status:'stopped'} : item));
        setRunning(false);
      }
    })();
    return () => {alive.current=false;stop.current=true;};
  }, []);
  const settled = entries.filter(item => ['ready','partial','error','stopped'].includes(item.status)).length;
  const status = running ? stopRequested ? '현재 분석 완료 후 중지합니다' : `${settled} / ${models.length} 모델 분석 완료` : stopRequested ? '분석 중지됨' : '전체 분석 완료';
  return <>
    <button className="back" disabled={running} onClick={onBack}>← 이미지 선택으로</button>
    <div className="page-heading"><div><h1>Extreme 비교</h1><p>{image.name} <span className="dot">·</span> 정답: {label(image.label)}</p></div>{running && <button className="secondary" disabled={stopRequested} onClick={()=>{stop.current=true;setStopRequested(true);}}>분석 중지</button>}</div>
    <div className="arena-progress" role="status"><span>{status}</span><progress max={models.length || 1} value={settled} aria-label="모델 분석 진행률" /></div>
    {models.length === 1 && <p className="notice">현재 모델이 1개여서 A와 B에 같은 모델이 표시됩니다. 다른 best.pth를 추가하면 서로 다른 모델을 비교할 수 있습니다.</p>}
    <div className="arena-overview"><table><caption>전체 모델 결과</caption><thead><tr><th>모델</th><th>예측</th><th>포트홀 확률</th><th>추론 시간</th><th>진행</th></tr></thead><tbody>{entries.map(entry=><tr key={entry.model.id}><th scope="row" title={entry.model.id}>{entry.model.name}</th><td>{entry.prediction ? label(entry.prediction.pred_class) : '—'}</td><td>{pct(entry.prediction?.probabilities?.pothole)}</td><td>{ms(entry.prediction?.timing?.inference_ms)}</td><td>{stageLabel[entry.status]}</td></tr>)}</tbody></table></div>
    <div className="arena-toolbar"><div className="arena-tabs" aria-label="비교할 시각화">{tabs.map(([id,name])=><button key={id} aria-pressed={tab===id} onClick={()=>setTab(id)}>{name}</button>)}</div>{tab==='layers' && <div className="arena-layer-controls"><label>레이어 종류<select value={layerKind} onChange={e=>setLayerKind(e.target.value)}><option value="activation">활성화</option><option value="attention">Attention</option></select></label><label>초기 → 후기<input type="range" aria-label="A/B 레이어 진행" min="0" max="100" value={progress} onChange={e=>setProgress(Number(e.target.value))} /></label></div>}</div>
    <div className="arena-columns">{[['A',a,setA],['B',b,setB]].map(([slot,id,onChange])=><ComparePanel key={slot} slot={slot} modelId={id} onChange={onChange} models={models} entries={entries} tab={tab} layerKind={layerKind} progress={progress} />)}</div>
  </>;
}
