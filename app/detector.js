// Mỗi vị trí dự đoán có một khung x1,y1,x2,y2 và 9 điểm theo thứ tự metadata.json.
const detector = (() => {
  let loading;
  async function load() {
    const root = '../models/detection/';
    const [session, metadata, config] = await Promise.all([
      ort.InferenceSession.create(root + 'gom-detector.onnx', {executionProviders: ['wasm']}),
      server.information(),
      fetch(root + 'config.json').then(r => r.json()).catch(() => ({}))
    ]);
    const threshold = config.threshold > 0 && config.threshold <= 1 ? config.threshold : 0.2;
    return {session, classes:metadata.classes, threshold};
  }

  // Diện tích giao chia cho diện tích hợp của hai khung.
  function overlap(a, b) {
    const w = Math.max(0, Math.min(a.x2,b.x2) - Math.max(a.x1,b.x1));
    const h = Math.max(0, Math.min(a.y2,b.y2) - Math.max(a.y1,b.y1));
    const area = r => (r.x2 - r.x1) * (r.y2 - r.y1);
    return w * h / (area(a) + area(b) - w * h);
  }

  function select(boxes, scores, classes) {
    const candidates = [], kept = [];
    const clip = x => Math.max(0, Math.min(1, x));
    for (let i = 0; i < boxes.length / 4; ++i) {
      const start = i * classes.length;
      let top = 0;
      for (let c = 1; c < classes.length; ++c)
        if (scores[start+c] > scores[start+top]) top = c;
      const score = scores[start + top];
      if (!(score >= 0.001)) continue;
      const [x1,y1,x2,y2] = boxes.subarray(4*i,4*i+4).map(clip);
      if (x2 > x1 && y2 > y1) candidates.push({x1,y1,x2,y2,score,label:classes[top]});
    }
    // Loại khung trùng trong cùng loại, giữ khung có điểm cao hơn.
    candidates.sort((a,b) => b.score - a.score);
    for (const box of candidates) {
      if (kept.some(x => x.label === box.label && overlap(x,box) > 0.45)) continue;
      kept.push(box);
      if (kept.length === 100) break;
    }
    return kept;
  }

  async function detect(data) {
    const im = new Image();
    im.src = data;
    try { await im.decode(); }
    catch { return {error:'Không đọc được ảnh. Hãy thử ảnh JPG, PNG hoặc WebP khác.'}; }
    const {width, height} = im;
    if (width * height > 25000000 || Math.min(width,height) < 32)
      return {error:'Mỗi chiều cần ít nhất 32 pixel và toàn ảnh tối đa 25 triệu pixel.'};

    loading ??= load().catch(e => { loading = null; throw e; });
    const {session, classes, threshold} = await loading;
    const start = performance.now();
    const side = 320, n = side * side;
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = side;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = 'white';
    ctx.fillRect(0,0,side,side);
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(im,0,0,side,side);
    const rgba = ctx.getImageData(0,0,side,side).data;
    const chw = new Float32Array(3*n);
    for (let i = 0; i < n; ++i)
      for (let c = 0; c < 3; ++c) chw[c*n+i] = rgba[i*4+c] / 255;
    const images = new ort.Tensor('float32',chw,[1,3,side,side]);
    const {boxes,scores} = await session.run({images});
    if (boxes.dims.at(-1) !== 4 || scores.dims.at(-1) !== classes.length ||
        scores.data.length * 4 !== boxes.data.length * classes.length)
      throw Error('Sai kích thước đầu ra của mô hình phát hiện.');
    const items = select(boxes.data, scores.data, classes);
    return {width,height,items,threshold,elapsed_ms: Math.round(performance.now()-start)};
  }
  return {detect};
})();
