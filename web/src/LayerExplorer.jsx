import React, { useState } from 'react';

export default function LayerExplorer({ maps = [], kind: controlledKind, progress: controlledProgress }) {
  const [kind, setKind] = useState('activation');
  const [progress, setProgress] = useState(0);
  const activeKind = controlledKind ?? kind;
  const activeProgress = controlledProgress ?? progress;
  const layers = maps.filter(item => item.kind === activeKind);
  const index = Math.round((layers.length - 1) * activeProgress / 100);
  const layer = layers[index];
  const controlled = controlledKind !== undefined;
  return <div className="layer-explorer">
    {!controlled && <div className="layer-controls"><div className="filters" aria-label="레이어 시각화 종류">
      <button aria-pressed={kind === 'activation'} onClick={() => {setKind('activation');setProgress(0);}}>활성화</button>
      <button aria-pressed={kind === 'attention'} onClick={() => {setKind('attention');setProgress(0);}}>Attention</button>
    </div><label className="layer-range">레이어 위치<input type="range" min="0" max="100" value={progress} onChange={e => setProgress(Number(e.target.value))} aria-label="레이어 위치" /></label></div>}
    {layer ? <figure><figcaption>{layer.name} <span className="layer-count">{index + 1} / {layers.length}</span></figcaption><img src={layer.image} alt={`${layer.name} ${activeKind === 'activation' ? '활성화' : 'Attention'}`} /><p>{layer.description}</p></figure>
      : <p className="notice">이 모델에서 {activeKind === 'activation' ? '레이어 활성화' : '레이어 Attention'}를 제공하지 않습니다.</p>}
  </div>;
}
