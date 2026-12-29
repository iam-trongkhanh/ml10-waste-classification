// Ảnh chỉ tồn tại trong tab này. Trình duyệt lấy tệp tĩnh cùng miền.
const element = document;
const server = (() => {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL('./',location.href).href;
  let session, info;
  async function information() {
    if (!info) info = await fetch('./metadata.json').then(r=>r.json());
    return info;
  }
  function canvas(w,h) {
    const c=document.createElement('canvas');
    c.width=w; c.height=h;
    return c.getContext('2d',{willReadFrequently:true});
  }
  function quality(gray) {
    function stats(a) {
      const mean=a.reduce((s,x)=>s+x,0)/a.length;
      return [mean,Math.sqrt(a.reduce((s,x)=>s+(x-mean)**2,0)/a.length)];
    }
    const [mu,sd]=stats(gray);
    if (mu<22 || mu>240 || sd<9)
      return 'Ảnh quá tối, quá sáng hoặc ít chi tiết. Hãy chụp lại trên nền tương phản.';
    const edges=[];
    for(let y=2;y<222;y++) for(let x=2;x<222;x++) {
      const i=y*224+x;
      let sum=8*gray[i];
      for(const j of [-225,-224,-223,-1,1,223,224,225]) sum-=gray[i+j];
      edges.push(Math.max(0,Math.min(255,sum)));
    }
    return stats(edges)[1]<7?'Ảnh có thể bị mờ. Hãy lấy nét vào một vật rồi chụp lại.':'';
  }
  function overlay(im,cam) {
    const mask=canvas(7,7);
    const pixels=mask.createImageData(7,7);
    cam.forEach((x,i)=>pixels.data.set([Math.round(255*x),0,0,255],4*i));
    mask.putImageData(pixels,0,0);
    const f=Math.min(1,960/Math.max(im.width,im.height));
    const w=Math.max(1,Math.round(im.width*f)),h=Math.max(1,Math.round(im.height*f));
    const ctx=canvas(w,h);
    ctx.drawImage(mask.canvas,0,0,w,h);
    const map=ctx.getImageData(0,0,w,h);
    for(let i=0;i<map.data.length;i+=4) {
      const x=map.data[i]/255;
      const a=x<.5?[20,84,166]:[255,215,70];
      const b=x<.5?[255,215,70]:[239,37,27];
      for(let k=0;k<3;k++) map.data[i+k]=a[k]+(b[k]-a[k])*(2*x-(x<.5?0:1));
      map.data[i+3]=x*255*.68;
    }
    ctx.putImageData(map,0,0);
    ctx.globalCompositeOperation='destination-over';
    ctx.drawImage(im,0,0,w,h);
    ctx.fillStyle='white';ctx.fillRect(0,0,w,h);
    return ctx.canvas.toDataURL('image/jpeg',.9);
  }
  async function classify(data) {
    const im=new Image();
    im.src=data;
    try {await im.decode();} catch {return {error:'Không đọc được ảnh. Hãy thử ảnh JPG, PNG hoặc WebP khác.'};}
    if(im.width*im.height>25000000 || Math.min(im.width,im.height)<32)
      return {error:'Mỗi chiều cần ít nhất 32 pixel và toàn ảnh tối đa 25 triệu pixel.'};
    const ctx=canvas(224,224);
    ctx.fillStyle='white';ctx.fillRect(0,0,224,224);
    ctx.imageSmoothingQuality='high';
    ctx.drawImage(im,0,0,224,224);
    const rgb=ctx.getImageData(0,0,224,224).data;
    const n=224*224,x=new Float32Array(n*3),gray=new Float32Array(n);
    const mean=[.485,.456,.406],sd=[.229,.224,.225];
    for(let i=0;i<n;i++) {
      for(let c=0;c<3;c++) x[i+n*c]=(rgb[i*4+c]/255-mean[c])/sd[c];
      gray[i]=Math.round(rgb[4*i]*.299+rgb[4*i+1]*.587+rgb[4*i+2]*.114);
    }
    session ??= ort.InferenceSession.create('./gom.onnx',{executionProviders:['wasm']})
      .catch(err=>{session=null;throw err;});
    const [net,m]=await Promise.all([session,information()]);
    const start=performance.now();
    const {prob,cam}=await net.run({image:new ort.Tensor('float32',x,[1,3,224,224])});
    const top3=m.classes.map((label,i)=>({label,score:prob.data[i]}))
      .sort((a,b)=>b.score-a.score).slice(0,3);
    const q=quality(gray);
    return {top3,heatmap:overlay(im,cam.data),quality:q,threshold:m.threshold,
      uncertain:!!q||top3[0].score<m.threshold,elapsed_ms:Math.round(performance.now()-start)};
  }
  return {classify,information};
})();
