import React, { useEffect, useRef, useState } from 'react';
import Arena from './Arena.jsx';
import LayerExplorer from './LayerExplorer.jsx';

const className = value => value === 'pothole' ? '포트홀' : value === 'normal' ? '정상' : '정답 없음';
const percent = value => `${(value * 100).toFixed(1)}%`;
const TTA_LABELS = { none: '끄기', mean: '4-View Mean', hybrid: '4-View Hybrid' };
const VIEW_LABELS = { full: '원본 전체', hflip: '좌우 반전', road_square: '하단 도로', center_zoom: '중앙 0.7×' };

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
  const [models, setModels] = useState([]), [presets, setPresets] = useState([]), [model, setModel] = useState('');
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

  // Phase 2 inference controls (default values emit legacy {model_id, image_id} payload)
  const [activePreset, setActivePreset] = useState('');
  const [optionsOpen, setOptionsOpen] = useState(false);
  const [temperature, setTemperature] = useState(1.0);
  const [ttaMode, setTtaMode] = useState('none');
  const [wiseFtAlpha, setWiseFtAlpha] = useState(1.0);
  const [checkpointKind, setCheckpointKind] = useState('best');
  const [threshold, setThreshold] = useState(null);
  const [ensembleIds, setEnsembleIds] = useState([]);
  const [useCalibratedTemps, setUseCalibratedTemps] = useState(true);

  const input = useRef(), generation = useRef(0);
  const locked = busy || Boolean(xaiBusy) || screen === 'arena';

  async function refresh() {
    setLoading(true); setError('');
    try {
      const [catalog, gallery] = await Promise.all([api('/api/models'), api('/api/images')]);
      setModels(catalog.models);
      setPresets(catalog.presets || []);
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
  function resetOptions() {
    setActivePreset(''); setTemperature(1.0); setTtaMode('none'); setWiseFtAlpha(1.0);
    setCheckpointKind('best'); setThreshold(null); setEnsembleIds([]); setUseCalibratedTemps(true);
  }
  function applyPreset(presetId) {
    reset();
    if (!presetId) { resetOptions(); return; }
    const p = presets.find(item => item.id === presetId);
    if (!p) return;
    setActivePreset(p.id);
    setModel(p.model_id);
    setCheckpointKind(p.checkpoint_kind || 'best');
    setTemperature(Number(p.temperature ?? 1.0));
    setTtaMode(p.tta_mode || 'none');
    setWiseFtAlpha(Number(p.wise_ft_alpha ?? 1.0));
    setThreshold(p.threshold != null && Math.abs(p.threshold - 0.5) > 1e-4 ? Number(p.threshold) : null);
    setEnsembleIds(p.ensemble_model_ids || []);
    setUseCalibratedTemps(p.use_calibrated_temps !== false);
    setOptionsOpen(true);
  }
  function toggleEnsembleMember(id) {
    setActivePreset('');
    setEnsembleIds(prev => {
      const base = prev.length ? prev : (model ? [model] : []);
      if (base.includes(id)) {
        const next = base.filter(x => x !== id);
        return next.length <= 1 ? [] : next;
      }
      return [...base, id];
    });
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
  function buildInferRequest() {
    const primaryId = ensembleIds.length >= 2 ? ensembleIds[0] : model;
    const req = {model_id: primaryId, image_id: selected.id};
    const tVal = Number(temperature);
    if (Number.isFinite(tVal) && Math.abs(tVal - 1.0) > 1e-4) req.temperature = tVal;
    if (ttaMode !== 'none') req.tta_mode = ttaMode;
    if (wiseFtAlpha < 0.9999) req.wise_ft_alpha = Number(wiseFtAlpha);
    if (checkpointKind !== 'best') req.checkpoint_kind = checkpointKind;
    if (threshold !== null && Number.isFinite(Number(threshold))) req.threshold = Number(threshold);
    if (ensembleIds.length >= 2) {
      req.ensemble_model_ids = ensembleIds;
      req.use_calibrated_temps = useCalibratedTemps;
    }
    return req;
  }
  function buildExplainRequest(prediction) {
    const req = {
      model_id: prediction.model_id || model,
      image_id: selected.id,
      checkpoint_version: prediction.checkpoint_version,
    };
    const opts = prediction.applied_options;
    if (opts?.checkpoint_kind && opts.checkpoint_kind !== 'best') req.checkpoint_kind = opts.checkpoint_kind;
    if (opts?.wise_ft_alpha != null && opts.wise_ft_alpha < 0.9999) req.wise_ft_alpha = opts.wise_ft_alpha;
    return req;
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
    const request = buildInferRequest();
    setScreen('result'); setBusy(true); setError(''); setResult(null); setExplanations([]); setWeightMaps([]); setLayerMaps([]); setOcclusion(null);
    try {
      const prediction = await api('/api/infer', post(request));
      if (ticket !== generation.current) return;
      setResult(prediction); setBusy(false);
      await explain('native', buildExplainRequest(prediction), ticket);
    } catch (e) { if (ticket === generation.current) setError(e.message); }
    finally { if (ticket === generation.current) setBusy(false); }
  }

  const visible = images.filter(image => filter === 'all' || image.label === filter);
  const activeModel = models.find(item => item.id === model);
  const hasAdvanced = Math.abs(temperature - 1.0) > 1e-4 || ttaMode !== 'none' || wiseFtAlpha < 0.9999 || checkpointKind !== 'best' || threshold !== null || ensembleIds.length >= 2;
  const activePresetObj = presets.find(p => p.id === activePreset);
  const applied = result?.applied_options;

  return <div className="app">
    <header className="header">
      <a href="/" className="brand" aria-label="RoadCls 홈"><span className="brand-mark" aria-hidden="true">R<span>·</span></span><span>RoadCls <span className="brand-divider">/</span> <span className="brand-sub">포트홀 분석</span></span></a>
      <div className="model-picker"><label htmlFor="model">추론 모델</label><select id="model" value={model} disabled={locked || loading || !models.length} onChange={e => {reset(); setActivePreset(''); setEnsembleIds([]); setCheckpointKind('best'); setModel(e.target.value);}}>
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
            <div className="preview-detail"><strong>{selected?.name || '선택된 이미지 없음'}</strong><div className="detail-row"><span>정답</span><span className={`label-text ${selected?.label || ''}`}>{selected ? className(selected.label) : '—'}</span></div><div className="detail-row"><span>선택 모델</span><span className="model-name">{ensembleIds.length >= 2 ? `이종 앙상블 (${ensembleIds.length}종)` : (activeModel?.name || '—')}</span></div></div>

            {presets.length > 0 && <div className="preset-box">
              <label htmlFor="preset-select">연구 추천 프리셋 (2차 실험 반영)</label>
              <select id="preset-select" value={activePreset} disabled={locked || loading} onChange={e => applyPreset(e.target.value)}>
                <option value="">직접 설정 (기본 추론)</option>
                {presets.map(p => <option key={p.id} value={p.id}>{p.label}</option>)}
              </select>
              {activePresetObj && <p className="preset-desc">{activePresetObj.description}</p>}
            </div>}

            <div className="advanced-box">
              <button type="button" className="advanced-toggle" aria-expanded={optionsOpen} disabled={locked} onClick={() => setOptionsOpen(v => !v)}>
                <span>온도·TTA·WiSE-FT·앙상블 설정 {hasAdvanced && <em className="opt-badge">적용됨</em>}</span>
                <span>{optionsOpen ? '▲' : '▼'}</span>
              </button>
              {optionsOpen && <div className="advanced-body">
                <div className="opt-row">
                  <label htmlFor="temp-input">온도 스케일링 (T)</label>
                  <div className="opt-inline">
                    <input id="temp-input" type="number" min="0.05" max="25" step="0.05" value={temperature} disabled={locked} onChange={e => {setActivePreset(''); setTemperature(Number(e.target.value) || 1.0);}} />
                    <button type="button" className="chip" disabled={locked} onClick={() => {setActivePreset(''); setTemperature(1.0);}}>1.0</button>
                    {activeModel?.has_calibrated_temperature && <button type="button" className="chip accent" disabled={locked} onClick={() => {setActivePreset(''); setTemperature(activeModel.default_temperature);}}>보정 {activeModel.default_temperature.toFixed(2)}</button>}
                  </div>
                </div>

                <div className="opt-row">
                  <label htmlFor="tta-select">4-View 다중 스케일 TTA</label>
                  <select id="tta-select" value={ttaMode} disabled={locked} onChange={e => {setActivePreset(''); setTtaMode(e.target.value);}}>
                    <option value="none">끄기 (단일 원본)</option>
                    <option value="mean">4-View Mean (보정 로짓 평균)</option>
                    <option value="hybrid">4-View Hybrid (0.5·원본 + 0.5·최대뷰)</option>
                  </select>
                </div>

                <div className="opt-row">
                  <label htmlFor="wise-select">WiSE-FT 가중치 보간 (α)</label>
                  <select id="wise-select" value={String(wiseFtAlpha)} disabled={locked} onChange={e => {setActivePreset(''); setWiseFtAlpha(Number(e.target.value));}}>
                    <option value="1">α = 1.00 (순수 파인튜닝)</option>
                    <option value="0.85">α = 0.85</option>
                    <option value="0.7">α = 0.70 (균형 추천 · DS-02 + OOD 동시 최고)</option>
                    <option value="0.5">α = 0.50 (극한 OOD 재현율)</option>
                    <option value="0.3">α = 0.30</option>
                  </select>
                  {wiseFtAlpha < 1.0 && activeModel && activeModel.supports_wise_ft === false && <p className="opt-warn">주의: {activeModel.arch}는 BatchNorm CNN으로 WiSE-FT 보간 시 통계 불일치가 발생합니다. Swin-B·ViT 계열에 권장합니다.</p>}
                </div>

                {activeModel?.has_valloss && <div className="opt-row">
                  <label htmlFor="ckpt-select">체크포인트 가중치</label>
                  <select id="ckpt-select" value={checkpointKind} disabled={locked} onChange={e => {setActivePreset(''); setCheckpointKind(e.target.value);}}>
                    <option value="best">best.pth (최고 Val F1)</option>
                    <option value="best_valloss">best_valloss.pth (최저 Val Loss)</option>
                  </select>
                </div>}

                <div className="opt-row">
                  <label htmlFor="thresh-input">분류 임계값 (t)</label>
                  <div className="opt-inline">
                    <input id="thresh-input" type="number" min="0.01" max="0.99" step="0.05" value={threshold ?? 0.5} disabled={locked} onChange={e => {setActivePreset(''); const v = Number(e.target.value); setThreshold(Math.abs(v - 0.5) < 1e-4 ? null : v);}} />
                    <button type="button" className="chip" disabled={locked} onClick={() => {setActivePreset(''); setThreshold(null);}}>0.50</button>
                    {activeModel?.t_star_calibrated != null && Math.abs(activeModel.t_star_calibrated - 0.5) > 1e-4 && <button type="button" className="chip accent" disabled={locked} onClick={() => {setActivePreset(''); setThreshold(activeModel.t_star_calibrated);}}>t* {activeModel.t_star_calibrated.toFixed(2)}</button>}
                  </div>
                </div>

                {models.length >= 2 && <div className="opt-row">
                  <div className="opt-label-bar"><span>이종 앙상블 결합 ({ensembleIds.length >= 2 ? `${ensembleIds.length}개 선택` : '단일 모델'})</span>{ensembleIds.length >= 2 && <button type="button" className="chip" onClick={() => {setActivePreset(''); setEnsembleIds([]);}}>해제</button>}</div>
                  <div className="ensemble-list">
                    {models.map(m => {
                      const checked = ensembleIds.length >= 2 ? ensembleIds.includes(m.id) : false;
                      return <label key={m.id} className={`ens-item ${checked ? 'checked' : ''}`}>
                        <input type="checkbox" checked={checked} disabled={locked} onChange={() => toggleEnsembleMember(m.id)} />
                        <span title={m.id}>{m.name}</span>
                        {m.has_calibrated_temperature && <small>T={m.default_temperature.toFixed(2)}</small>}
                      </label>;
                    })}
                  </div>
                  {ensembleIds.length >= 2 && <label className="ens-cal-toggle">
                    <input type="checkbox" checked={useCalibratedTemps} disabled={locked} onChange={e => {setActivePreset(''); setUseCalibratedTemps(e.target.checked);}} />
                    <span>멤버별 DS-02 보정 온도 자동 적용</span>
                  </label>}
                </div>}

                {hasAdvanced && <button type="button" className="secondary opt-reset" disabled={locked} onClick={resetOptions}>옵션 초기화</button>}
              </div>}
            </div>

            <button className="primary infer" disabled={!selected || !model || locked || loading} onClick={infer}>{busy ? '이미지 업로드 중' : '추론 시작'} <span aria-hidden="true">↗</span></button>
            <button className="extreme-button" disabled={!selected || !models.length || locked || loading} onClick={()=>{reset();setScreen('arena');}}>Extreme · 전체 모델 비교</button>
          </aside>
        </div>
      </> : <>
        <button className="back" disabled={locked} onClick={reset}>← 이미지 선택으로</button>
        <div className="page-heading result-heading"><div><h1>추론 결과</h1><p>{selected?.name} <span className="dot">·</span> {result?.member_predictions ? `이종 앙상블 (${result.member_predictions.length}종)` : activeModel?.name}</p>
          {applied && (Math.abs(applied.temperature - 1.0) > 1e-3 || applied.tta_mode !== 'none' || applied.wise_ft_alpha < 0.9999 || applied.checkpoint_kind !== 'best' || applied.ensemble_model_ids?.length >= 2 || Math.abs((applied.threshold ?? 0.5) - 0.5) > 1e-3) && <div className="applied-badges">
            {applied.ensemble_model_ids?.length >= 2 && <span className="opt-badge">앙상블 {applied.ensemble_model_ids.length}종{applied.use_calibrated_temps ? ' (보정 T)' : ''}</span>}
            {!applied.ensemble_model_ids?.length && Math.abs(applied.temperature - 1.0) > 1e-3 && <span className="opt-badge">온도 T={applied.temperature.toFixed(2)}</span>}
            {applied.tta_mode !== 'none' && <span className="opt-badge">{TTA_LABELS[applied.tta_mode]}</span>}
            {applied.wise_ft_alpha < 0.9999 && <span className="opt-badge">WiSE-FT α={applied.wise_ft_alpha.toFixed(2)}</span>}
            {applied.checkpoint_kind === 'best_valloss' && <span className="opt-badge">best_valloss.pth</span>}
            {Math.abs((applied.threshold ?? 0.5) - 0.5) > 1e-3 && <span className="opt-badge">임계값 t={applied.threshold.toFixed(2)}</span>}
          </div>}
        </div>{result && <span className={`verdict ${result.pred_class}`}>{className(result.pred_class)}</span>}</div>
        {busy ? <div className="inference-loading" role="status"><span className="spinner" /><h2>이미지를 분석하고 있습니다</h2><p>{ensembleIds.length >= 2 ? '선택한 앙상블 모델들을 순차 추론하고 있습니다.' : wiseFtAlpha < 1.0 ? 'WiSE-FT 가중치 보간 모델을 준비하고 있습니다.' : '선택한 모델을 불러와 추론합니다.'}</p></div> : result ? <>
          <div className="result-grid">
            <figure><figcaption>원본 이미지</figcaption><div className="result-image"><img src={selected.url} alt="원본 이미지" /></div></figure>
            <figure><figcaption>예측 이미지</figcaption><div className="result-image"><img src={result.annotated_image} alt="예측 라벨과 출력 확률이 표시된 이미지" /></div></figure>
            <section className="prediction" aria-label="예측 정보"><h2>분류 결과</h2><dl><div><dt>정답</dt><dd>{className(result.ground_truth)}</dd></div><div><dt>예측</dt><dd className={`label-text ${result.pred_class}`}>{className(result.pred_class)}</dd></div>{result.ground_truth && <div><dt>일치 여부</dt><dd>{result.ground_truth === result.pred_class ? '일치' : '불일치'}</dd></div>}<div><dt>모델 추론</dt><dd>{result.timing ? `${result.timing.inference_ms.toFixed(1)} ms` : '—'}</dd></div></dl><h3>출력 확률</h3>{Object.entries(result.probabilities).map(([key,value]) => <div className={`probability ${key}`} key={key}><div><span>{className(key)}</span><strong>{percent(value)}</strong></div><div className="prob-track"><span style={{width:percent(value)}} /></div></div>)}
            {result.raw_probabilities && <div className="raw-compare"><span>보정 전 (T=1.0 원본)</span><strong>포트홀 {percent(result.raw_probabilities.pothole)}</strong></div>}
            </section>
          </div>

          {result.tta_views && <section className="phase2-breakdown" aria-label="4-View TTA 상세">
            <div className="section-heading"><div><h2>4-View TTA 뷰별 포트홀 확률</h2><p>결합 방식: {TTA_LABELS[applied?.tta_mode]} · 온도 T={applied?.temperature.toFixed(2)}</p></div><span className="tag">TTA</span></div>
            <div className="tta-grid">{Object.entries(result.tta_views).map(([view, prob]) => <div className="tta-card" key={view}><span>{VIEW_LABELS[view] || view}</span><strong>{percent(prob)}</strong><div className="prob-track"><span style={{width:percent(prob)}} /></div></div>)}</div>
          </section>}

          {result.member_predictions && <section className="phase2-breakdown" aria-label="앙상블 멤버 상세">
            <div className="section-heading"><div><h2>이종 앙상블 멤버별 결과</h2><p>각 모델의 온도 보정 로짓을 평균해 최종 판정을 도출했습니다. 아래 XAI는 대표 모델({result.member_predictions[0]?.name}) 기준입니다.</p></div><span className="tag">Ensemble</span></div>
            <div className="arena-overview"><table><thead><tr><th>모델</th><th>온도 T</th><th>포트홀 확률</th><th>개별 판정</th><th>추론 시간</th></tr></thead><tbody>
              {result.member_predictions.map(m => <tr key={m.model_id}><th>{m.name}</th><td>{m.temperature.toFixed(2)}</td><td><strong>{percent(m.probabilities.pothole)}</strong></td><td className={`label-text ${m.pred_class}`}>{className(m.pred_class)}</td><td>{m.inference_ms.toFixed(1)} ms</td></tr>)}
            </tbody></table></div>
          </section>}

          <section className="xai-section"><div className="section-heading"><div><h2>모델이 살펴본 영역</h2><p>분석 대상: 포트홀{result.member_predictions ? ` · 대표 모델: ${result.member_predictions[0]?.name}` : ''}</p></div><span className="tag">XAI</span></div>
            {xaiBusy === 'native' ? <div className="inline-loading" role="status"><span className="spinner" />모델의 판단 영역을 계산하고 있습니다.</div> : <div className="xai-grid">{explanations.map((view,i) => <figure key={`${view.name}-${i}`}><figcaption>{view.name}</figcaption><img src={view.image} alt={`${view.name} 시각화`} /></figure>)}</div>}
            {!xaiBusy && !explanations.length && <p className="notice">이 모델의 시각화 결과가 없습니다.</p>}
            {xaiError && <div className="alert" role="alert">{xaiError}<button className="secondary" disabled={locked} onClick={() => explain('native', buildExplainRequest(result))}>XAI 다시 시도</button></div>}
          </section>
          {weightMaps.length > 0 && <section className="weight-section"><div className="section-heading"><div><h2>Weight map</h2><p>학습된 필터·분류 가중치와 현재 이미지의 어텐션 가중치</p></div></div><div className="weight-grid">{weightMaps.map((view,i) => <figure key={`${view.kind}-${i}`}><figcaption>{view.name}</figcaption><div className={`weight-image ${view.kind}`}><img src={view.image} alt={view.name} /></div><p>{view.description}</p></figure>)}</div></section>}
          {layerMaps.length > 0 && <section className="layer-section"><div className="section-heading"><div><h2>레이어 흐름</h2><p>초기부터 후기까지 레이어의 반응을 비교합니다.</p></div></div><LayerExplorer maps={layerMaps} /></section>}
          <section className="occlusion-section"><div className="section-heading"><div><h2>가림 실험</h2><p>이미지 일부를 가리고 포트홀 확률의 변화를 확인합니다.</p></div><button className="secondary" disabled={locked} onClick={() => explain('occlusion', buildExplainRequest(result))}>{xaiBusy === 'occlusion' ? '가림 실험 계산 중…' : occlusion ? '가림 실험 다시 실행' : '가림 실험 실행'}</button></div>
            {xaiBusy === 'occlusion' && <div className="inline-loading" role="status"><span className="spinner" />여러 영역을 차례로 가려 분석하고 있습니다.</div>}
            {occlusion && <div className="occlusion-result">{occlusion.maps.map((view,i) => <figure key={i}><img src={view.image} alt="가림 실험 히트맵" /><figcaption className="color-key"><span>가리면 포트홀 확률 상승</span><span className="color-ramp" /><span>가리면 포트홀 확률 하락</span></figcaption></figure>)}<div><h3>가리기 전과 후의 확률을 비교합니다</h3><p><strong className="occlusion-positive">빨강 · 가리면 포트홀 확률이 낮아지는 영역</strong></p><p><strong className="occlusion-negative">파랑 · 가리면 포트홀 확률이 높아지는 영역</strong></p><p>진하기는 가렸을 때 확률이 변한 크기입니다. 이 이미지에서 색이 진할수록 변화가 큽니다. 색은 실제 포트홀의 위치나 정답을 뜻하지 않습니다.</p><p className="occlusion-count">{occlusion.evaluations}개 영역 분석</p></div></div>}
          </section>
        </> : <div className="empty"><h2>추론을 완료하지 못했습니다.</h2><button className="primary" disabled={locked} onClick={infer}>다시 추론</button></div>}
      </>}
    </main><footer><span>RoadCls</span><span>포트홀 분류 연구 · 모델 시연</span></footer>
  </div>;
}
