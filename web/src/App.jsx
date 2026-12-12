import React, { useEffect, useRef, useState } from 'react';
import Arena from './Arena.jsx';
import LayerExplorer from './LayerExplorer.jsx';

const className = value => value === 'pothole' ? '포트홀' : value === 'normal' ? '정상' : '정답 없음';
const percent = value => `${(value * 100).toFixed(1)}%`;

// ngrok 무료 도메인의 브라우저 경고 페이지가 API 응답(JSON) 대신 반환되지 않도록 건너뛴다.
const NGROK_HEADER = {'ngrok-skip-browser-warning': '1'};
async function api(path, options = {}) {
  const response = await fetch(path, {...options, headers: {...NGROK_HEADER, ...options.headers}});
  let data;
  try { data = await response.json(); } catch { throw new Error('서버에 연결할 수 없습니다. 서버 상태를 확인하세요.'); }
  if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '요청을 처리할 수 없습니다. 다시 시도하세요.');
  return data;
}
const post = body => ({method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body)});

export default function App() {
  const [models, setModels] = useState([]), [model, setModel] = useState('');
  const [images, setImages] = useState([]), [selected, setSelected] = useState(null);
  const [notices, setNotices] = useState([]), [error, setError] = useState('');
  const [loading, setLoading] = useState(true), [busy, setBusy] = useState(false);
  const [screen, setScreen] = useState('select'), [result, setResult] = useState(null);
  const [explanations, setExplanations] = useState([]), [occlusion, setOcclusion] = useState(null);
  const [weightMaps, setWeightMaps] = useState([]);
  const [layerMaps, setLayerMaps] = useState([]);
  const [xaiBusy, setXaiBusy] = useState(''), [xaiError, setXaiError] = useState('');
  const [filter, setFilter] = useState('all'), [limit, setLimit] = useState(24);
  const [dragging, setDragging] = useState(false);
  const [publicUrl, setPublicUrl] = useState(''), [copied, setCopied] = useState(false);
  const input = useRef(), generation = useRef(0);
  const locked = busy || Boolean(xaiBusy) || screen === 'arena';

  async function refresh() {
    setLoading(true); setError('');
    try {
      const [catalog, gallery] = await Promise.all([api('/api/models'), api('/api/images')]);
      setModels(catalog.models);
      setModel(previous => catalog.models.some(m => m.id === previous) ? previous : catalog.models[0]?.id || '');
      setImages(gallery.images); setNotices(gallery.warnings || []);
    } catch (e) { setError(e.message); }
    finally { setLoading(false); }
  }
  useEffect(() => { refresh(); return () => { generation.current++; }; }, []);
  useEffect(() => { api('/api/tunnel').then(t => setPublicUrl(t.public_url || '')).catch(() => {}); }, []);
  async function copyUrl() {
    try { await navigator.clipboard.writeText(publicUrl); setCopied(true); setTimeout(() => setCopied(false), 1500); } catch { /* clipboard unavailable */ }
  }

  function reset() {
    generation.current++; setResult(null); setExplanations([]); setWeightMaps([]); setLayerMaps([]); setOcclusion(null); setXaiError(''); setError(''); setScreen('select');
  }
  function select(item) { reset(); setSelected(item); }
  async function upload(file) {
    if (!file || locked) return;
    if (file.size > 12 * 1024 * 1024) { setError('이미지는 12MB 이하로 업로드하세요.'); return; }
    setBusy(true); setError('');
    const body = new FormData(); body.append('file', file);
    try { const item = await api('/api/uploads', {method:'POST', body}); select(item); }
    catch (e) { setError(e.message); }
    finally { setBusy(false); if (input.current) input.current.value = ''; }
  }
  async function explain(method, request, ticket = generation.current) {
    setXaiBusy(method); setXaiError('');
    try {
      const data = await api('/api/explain', post({...request, method, target_class:1}));
      if (generation.current !== ticket) return;
      if (method === 'native') { setExplanations(data.maps); setWeightMaps(data.weight_maps || []); setLayerMaps(data.layer_maps || []); } else setOcclusion(data);
    } catch (e) { if (generation.current === ticket) setXaiError(e.message); }
    finally { if (generation.current === ticket) setXaiBusy(''); }
  }
  async function infer() {
    if (!selected || !model || locked) return;
    const ticket = ++generation.current;
    const request = {model_id:model, image_id:selected.id};
    setScreen('result'); setBusy(true); setError(''); setResult(null); setExplanations([]); setWeightMaps([]); setLayerMaps([]); setOcclusion(null);
    try {
      const prediction = await api('/api/infer', post(request));
      if (ticket !== generation.current) return;
      setResult(prediction); setBusy(false);
      await explain('native', {...request,checkpoint_version:prediction.checkpoint_version}, ticket);
    } catch (e) { if (ticket === generation.current) setError(e.message); }
    finally { if (ticket === generation.current) setBusy(false); }
  }

  const visible = images.filter(image => filter === 'all' || image.label === filter);
  const activeModel = models.find(item => item.id === model);

  return <div className="app">
    <header className="header">
      <a href="/" className="brand" aria-label="RoadCls 홈"><span className="brand-mark" aria-hidden="true">R<span>·</span></span><span>RoadCls <span className="brand-divider">/</span> <span className="brand-sub">포트홀 분석</span></span></a>
      <div className="model-picker"><label htmlFor="model">추론 모델</label><select id="model" value={model} disabled={locked || loading || !models.length} onChange={e => {reset(); setModel(e.target.value);}}>
        {!models.length && <option value="">모델 없음</option>}
        {models.map(item => <option key={item.id} value={item.id}>{item.name} · {item.id}</option>)}
      </select><button className="icon-button" onClick={refresh} disabled={locked || loading} aria-label="목록 새로고침">↻</button></div>
      {publicUrl && <div className="tunnel" role="status"><span className="tunnel-tag">ngrok 외부 접속</span><a href={publicUrl} target="_blank" rel="noreferrer">{publicUrl}</a><button className="secondary" onClick={copyUrl}>{copied ? '복사됨' : '복사'}</button></div>}
    </header>
    <main>
      {error && <div role="alert" className="alert">{error}<button onClick={() => setError('')} aria-label="오류 닫기">×</button></div>}
      {notices.map((notice, i) => <p className="notice" key={i}>{notice}</p>)}
      {!loading && !models.length && <p className="notice">runs/에 best.pth가 없습니다. 학습 결과를 배치한 뒤 목록을 새로고침하세요.</p>}
      {screen === 'arena' ? <Arena models={models} image={selected} request={(path,body)=>api(path,post(body))} onBack={reset} /> : screen === 'select' ? <>
        <div className="page-heading"><div><h1>사진으로 확인하는 도로 상태</h1><p>이미지를 선택하고, 모델의 예측과 판단 영역을 살펴보세요.</p></div><span className="tag">이미지 분류</span></div>
        <div className="workspace">
          <section className="library" aria-label="이미지 라이브러리">
            <div className="section-heading"><h2>이미지 라이브러리 <span>{images.length}</span></h2><div className="filters" aria-label="정답별 필터">
              {[['all','전체'],['normal','정상'],['pothole','포트홀']].map(([key,label]) => <button key={key} disabled={locked} aria-pressed={filter === key} onClick={() => {setFilter(key); setLimit(24);}}>{label}</button>)}
            </div></div>
            <div className={`upload-zone ${dragging ? 'dragging' : ''}`} onDragOver={e => {e.preventDefault(); if (!locked) setDragging(true);}} onDragLeave={() => setDragging(false)} onDrop={e => {e.preventDefault(); setDragging(false); upload(e.dataTransfer.files[0]);}}>
              <span className="upload-symbol" aria-hidden="true">↑</span><div><strong>직접 촬영한 이미지도 확인해 보세요</strong><p>여기로 끌어 놓거나 파일을 선택하세요. 최대 12MB</p></div><button className="secondary" disabled={locked} onClick={() => input.current.click()}>이미지 업로드</button>
              <input ref={input} aria-label="이미지 파일" type="file" accept="image/jpeg,image/png,image/webp,image/bmp" onChange={e => upload(e.target.files[0])} hidden />
            </div>
            {loading ? <div className="empty" role="status"><span className="spinner" />이미지 목록을 불러오는 중입니다.</div> : !visible.length ? <div className="empty"><span className="empty-frame" aria-hidden="true">▧</span><h3>{images.length ? '이 라벨의 이미지가 없습니다.' : '아직 등록된 이미지가 없습니다.'}</h3><p>images/에 이미지를 넣거나 위에서 직접 업로드하세요.</p></div> : <>
              <div className="image-grid">{visible.slice(0, limit).map(item => <button disabled={locked} className={`image-tile ${selected?.id === item.id ? 'selected' : ''}`} key={item.id} onClick={() => select(item)} aria-label={`${item.name} 선택`} aria-pressed={selected?.id === item.id}>
                <div className="tile-image"><img src={item.url} alt={item.name} loading="lazy" /><span className={`image-label ${item.label || ''}`}>{className(item.label)}</span>{selected?.id === item.id && <span className="selection-check" aria-hidden="true">✓</span>}</div><span className="tile-name" title={item.name}>{item.name}</span>
              </button>)}</div>
              {visible.length > limit && <button className="secondary more" disabled={locked} onClick={() => setLimit(limit + 24)}>이미지 더 보기 · {visible.length - limit}장</button>}
            </>}
          </section>
          <aside className="preview">
            <div className="section-heading"><h2>선택한 이미지</h2>{selected && <span className="tag">미리보기</span>}</div>
            <div className={`preview-image ${selected ? '' : 'placeholder'}`}>
              {selected ? <img src={selected.url} alt={`${selected.name} 미리보기`} /> : <div><span className="empty-frame" aria-hidden="true">▧</span><p>라이브러리에서 이미지를 선택하세요</p></div>}
            </div>
            <div className="preview-detail"><strong>{selected?.name || '선택된 이미지 없음'}</strong><div className="detail-row"><span>정답</span><span className={`label-text ${selected?.label || ''}`}>{selected ? className(selected.label) : '—'}</span></div><div className="detail-row"><span>선택 모델</span><span className="model-name">{activeModel?.name || '—'}</span></div></div>
            <button className="primary infer" disabled={!selected || !model || locked || loading} onClick={infer}>{busy ? '이미지 업로드 중' : '추론 시작'} <span aria-hidden="true">↗</span></button>
            <button className="extreme-button" disabled={!selected || !models.length || locked || loading} onClick={()=>{reset();setScreen('arena');}}>Extreme · 전체 모델 비교</button>
          </aside>
        </div>
      </> : <>
        <button className="back" disabled={locked} onClick={reset}>← 이미지 선택으로</button>
        <div className="page-heading result-heading"><div><h1>추론 결과</h1><p>{selected?.name} <span className="dot">·</span> {activeModel?.name}</p></div>{result && <span className={`verdict ${result.pred_class}`}>{className(result.pred_class)}</span>}</div>
        {busy ? <div className="inference-loading" role="status"><span className="spinner" /><h2>이미지를 분석하고 있습니다</h2><p>선택한 모델을 불러와 추론합니다.</p></div> : result ? <>
          <div className="result-grid">
            <figure><figcaption>원본 이미지</figcaption><div className="result-image"><img src={selected.url} alt="원본 이미지" /></div></figure>
            <figure><figcaption>예측 이미지</figcaption><div className="result-image"><img src={result.annotated_image} alt="예측 라벨과 출력 확률이 표시된 이미지" /></div></figure>
            <section className="prediction" aria-label="예측 정보"><h2>분류 결과</h2><dl><div><dt>정답</dt><dd>{className(result.ground_truth)}</dd></div><div><dt>예측</dt><dd className={`label-text ${result.pred_class}`}>{className(result.pred_class)}</dd></div>{result.ground_truth && <div><dt>일치 여부</dt><dd>{result.ground_truth === result.pred_class ? '일치' : '불일치'}</dd></div>}<div><dt>모델 추론</dt><dd>{result.timing ? `${result.timing.inference_ms.toFixed(1)} ms` : '—'}</dd></div></dl><h3>출력 확률</h3>{Object.entries(result.probabilities).map(([key,value]) => <div className={`probability ${key}`} key={key}><div><span>{className(key)}</span><strong>{percent(value)}</strong></div><div className="prob-track"><span style={{width:percent(value)}} /></div></div>)}</section>
          </div>
          <section className="xai-section"><div className="section-heading"><div><h2>모델이 살펴본 영역</h2><p>분석 대상: 포트홀</p></div><span className="tag">XAI</span></div>
            {xaiBusy === 'native' ? <div className="inline-loading" role="status"><span className="spinner" />모델의 판단 영역을 계산하고 있습니다.</div> : <div className="xai-grid">{explanations.map((view,i) => <figure key={`${view.name}-${i}`}><figcaption>{view.name}</figcaption><img src={view.image} alt={`${view.name} 시각화`} /></figure>)}</div>}
            {!xaiBusy && !explanations.length && <p className="notice">이 모델의 시각화 결과가 없습니다.</p>}
            {xaiError && <div className="alert" role="alert">{xaiError}<button className="secondary" disabled={locked} onClick={() => explain('native', {model_id:model,image_id:selected.id,checkpoint_version:result.checkpoint_version})}>XAI 다시 시도</button></div>}
          </section>
          {weightMaps.length > 0 && <section className="weight-section"><div className="section-heading"><div><h2>Weight map</h2><p>학습된 필터·분류 가중치와 현재 이미지의 어텐션 가중치</p></div></div><div className="weight-grid">{weightMaps.map((view,i) => <figure key={`${view.kind}-${i}`}><figcaption>{view.name}</figcaption><div className={`weight-image ${view.kind}`}><img src={view.image} alt={view.name} /></div><p>{view.description}</p></figure>)}</div></section>}
          {layerMaps.length > 0 && <section className="layer-section"><div className="section-heading"><div><h2>레이어 흐름</h2><p>초기부터 후기까지 레이어의 반응을 비교합니다.</p></div></div><LayerExplorer maps={layerMaps} /></section>}
          <section className="occlusion-section"><div className="section-heading"><div><h2>가림 실험</h2><p>이미지 일부를 가리고 포트홀 확률의 변화를 확인합니다.</p></div><button className="secondary" disabled={locked} onClick={() => explain('occlusion', {model_id:model,image_id:selected.id,checkpoint_version:result.checkpoint_version})}>{xaiBusy === 'occlusion' ? '가림 실험 계산 중…' : occlusion ? '가림 실험 다시 실행' : '가림 실험 실행'}</button></div>
            {xaiBusy === 'occlusion' && <div className="inline-loading" role="status"><span className="spinner" />여러 영역을 차례로 가려 분석하고 있습니다.</div>}
            {occlusion && <div className="occlusion-result">{occlusion.maps.map((view,i) => <figure key={i}><img src={view.image} alt="가림 실험 히트맵" /><figcaption className="color-key"><span>가리면 포트홀 확률 상승</span><span className="color-ramp" /><span>가리면 포트홀 확률 하락</span></figcaption></figure>)}<div><h3>가리기 전과 후의 확률을 비교합니다</h3><p><strong className="occlusion-positive">빨강 · 가리면 포트홀 확률이 낮아지는 영역</strong></p><p><strong className="occlusion-negative">파랑 · 가리면 포트홀 확률이 높아지는 영역</strong></p><p>진하기는 가렸을 때 확률이 변한 크기입니다. 이 이미지에서 색이 진할수록 변화가 큽니다. 색은 실제 포트홀의 위치나 정답을 뜻하지 않습니다.</p><p className="occlusion-count">{occlusion.evaluations}개 영역 분석</p></div></div>}
          </section>
        </> : <div className="empty"><h2>추론을 완료하지 못했습니다.</h2><button className="primary" disabled={locked} onClick={infer}>다시 추론</button></div>}
      </>}
    </main><footer><span>RoadCls</span><span>포트홀 분류 연구 · 모델 시연</span></footer>
  </div>;
}
