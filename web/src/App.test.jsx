import React from 'react';
import { act, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, it, expect, vi, afterEach } from 'vitest';
import App from './App.jsx';

afterEach(() => vi.unstubAllGlobals());

function mockApi(empty = false, publicUrl = null) {
  const calls = [];
  vi.stubGlobal('fetch', vi.fn(async (url, options) => {
    const body = options?.body && JSON.parse(options.body);
    calls.push([url, body]);
    const data = url === '/api/tunnel' ? {enabled: Boolean(publicUrl), public_url: publicUrl}
      : url === '/api/models' ? { models: empty ? [] : [{id:'first', name:'ViT'}, {id:'second', name:'ResNet'}] }
      : url === '/api/images' ? {images: empty ? [] : [{id:'photo', name:'road.jpg', label:'pothole', url:'/image.jpg'}], warnings:[]}
      : url === '/api/infer' ? {pred_class:'pothole', ground_truth:'pothole', probabilities:{normal:.1,pothole:.9}, annotated_image:'data:image/png;base64,AA', timing:{inference_ms:12.3,total_ms:24.6}}
      : {maps:[{name:'가림 실험',image:'data:image/png;base64,AA',signed:true,min:-.1,max:.5}],
         layer_maps:[{name:'Block 1', kind:'activation',image:'data:image/png;base64,AA'}, {name:'Block 1', kind:'attention',image:'data:image/png;base64,AA'}],
         weight_maps:[{name:'분류 헤드 가중치', image:'data:image/png;base64,AA', description:'학습된 가중치', kind:'classifier_weights'}]};
    return {ok:true, json:async () => data};
  }));
  return calls;
}

describe('demo workflow', () => {
  it('shows the ngrok public URL in the header only when a tunnel is open', async () => {
    mockApi(false, 'https://demo.ngrok-free.app');
    const {unmount} = render(<App />);
    expect(await screen.findByRole('link', {name:'https://demo.ngrok-free.app'})).toHaveAttribute('href', 'https://demo.ngrok-free.app');
    unmount();
    mockApi();
    render(<App />);
    await screen.findByRole('button', {name:/road.jpg/});
    expect(screen.queryByText('ngrok 외부 접속')).not.toBeInTheDocument();
  });

  it('previews first, sends the chosen model, and runs occlusion on demand', async () => {
    const calls = mockApi();
    const user = userEvent.setup();
    render(<App />);
    await user.click(await screen.findByRole('button', {name:/road.jpg/}));
    expect(calls.filter(([url]) => url === '/api/infer')).toHaveLength(0);
    await user.selectOptions(screen.getByLabelText('추론 모델'), 'second');
    await user.click(screen.getByRole('button', {name:'추론 시작'}));
    expect(await screen.findByText('추론 결과')).toBeInTheDocument();
    await waitFor(() => expect(screen.getByText('90.0%')).toBeInTheDocument());
    expect(await screen.findByRole('heading', {name:'Weight map'})).toBeInTheDocument();
    expect(screen.getByAltText('분류 헤드 가중치')).toBeInTheDocument();
    expect(screen.getByText('12.3 ms')).toBeInTheDocument();
    expect(screen.getByRole('heading', {name:'레이어 흐름'})).toBeInTheDocument();
    expect(calls.find(([url]) => url === '/api/infer')[1]).toEqual({model_id:'second', image_id:'photo'});
    await user.click(screen.getByRole('button', {name:'가림 실험 실행'}));
    await waitFor(() => expect(calls.some(([url, body]) => url === '/api/explain' && body.method === 'occlusion')).toBe(true));
    await user.selectOptions(screen.getByLabelText('추론 모델'), 'first');
    expect(screen.queryByText('추론 결과')).not.toBeInTheDocument();
    expect(screen.queryByRole('heading', {name:'Weight map'})).not.toBeInTheDocument();
  });

  it('shows empty catalogs and disables inference', async () => {
    mockApi(true);
    render(<App />);
    expect(await screen.findByText(/best.pth가 없습니다/)).toBeInTheDocument();
    expect(screen.getByRole('button', {name:'추론 시작'})).toBeDisabled();
    expect(screen.getByText(/아직 등록된 이미지가 없습니다/)).toBeInTheDocument();
  });

  it('Extreme runs every model once, then changes A/B without another request', async () => {
    const calls = mockApi();
    const user = userEvent.setup();
    render(<App />);
    await user.click(await screen.findByRole('button', {name:/road.jpg/}));
    await user.click(screen.getByRole('button', {name:'Extreme · 전체 모델 비교'}));
    expect(await screen.findByRole('heading', {name:'Extreme 비교'})).toBeInTheDocument();
    await waitFor(() => expect(screen.getByText('전체 분석 완료')).toBeInTheDocument());
    expect(calls.filter(([url]) => url === '/api/infer').map(([,body])=>body.model_id)).toEqual(['first','second']);
    expect(calls.filter(([url, body]) => url === '/api/explain' && body.method === 'occlusion')).toHaveLength(2);
    const count = calls.length;
    await user.selectOptions(screen.getByLabelText('A 모델'), 'second');
    await user.selectOptions(screen.getByLabelText('B 모델'), 'first');
    expect(calls).toHaveLength(count);
    await user.click(screen.getByRole('button', {name:'레이어 흐름'}));
    expect(screen.getAllByText('Block 1').length).toBeGreaterThan(0);
  });

  it('Extreme continues when a checkpoint fails', async () => {
    mockApi();
    const fetcher = globalThis.fetch;
    vi.stubGlobal('fetch', vi.fn(async (url, options) => {
      if (url === '/api/infer' && JSON.parse(options.body).model_id === 'first')
        return {ok:false,json:async()=>({detail:'모델 로드 실패'})};
      return fetcher(url, options);
    }));
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', {name:/road.jpg/}));
    await user.click(screen.getByRole('button', {name:'Extreme · 전체 모델 비교'}));
    await waitFor(() => expect(screen.getByText('전체 분석 완료')).toBeInTheDocument());
    expect(screen.getAllByText('모델 로드 실패').length).toBeGreaterThan(0);
    expect(screen.getAllByText('90.0%').length).toBeGreaterThan(0);
  });

  it('stopping Extreme finishes the current request without starting another model', async () => {
    const calls = mockApi();
    const fetcher = globalThis.fetch;
    let finish;
    vi.stubGlobal('fetch',vi.fn((url, options) => {
      if (url === '/api/infer' && JSON.parse(options.body).model_id === 'first')
        return new Promise(resolve => {finish = () => resolve(fetcher(url, options));});
      return fetcher(url,options);
    }));
    const user = userEvent.setup(); render(<App />);
    await user.click(await screen.findByRole('button', {name:/road.jpg/}));
    await user.click(screen.getByRole('button',{name:'Extreme · 전체 모델 비교'}));
    await user.click(screen.getByRole('button',{name:'분석 중지'}));
    await act(async()=>{finish();});
    expect(await screen.findByText('분석 중지됨')).toBeInTheDocument();
    expect(calls.filter(([url])=>url==='/api/infer')).toHaveLength(1);
    expect(calls.filter(([url])=>url==='/api/explain')).toHaveLength(0);
  });

  it('applies Phase 2 temperature, TTA, WiSE-FT, and ensemble controls when configured', async () => {
    const calls = mockApi();
    const user = userEvent.setup();
    render(<App />);
    await user.click(await screen.findByRole('button', {name:/road.jpg/}));
    await user.click(screen.getByRole('button', {name:/온도·TTA·WiSE-FT·앙상블 설정/}));
    await user.selectOptions(screen.getByLabelText('4-View 다중 스케일 TTA'), 'hybrid');
    await user.selectOptions(screen.getByLabelText('WiSE-FT 가중치 보간 (α)'), '0.7');
    await user.click(screen.getByRole('button', {name:'추론 시작'}));
    expect(await screen.findByText('추론 결과')).toBeInTheDocument();
    const inferBody = calls.find(([url]) => url === '/api/infer')[1];
    expect(inferBody).toEqual({model_id:'first', image_id:'photo', tta_mode:'hybrid', wise_ft_alpha:0.7});
  });
});
