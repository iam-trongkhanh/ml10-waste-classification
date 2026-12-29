const $ = id => element.querySelector('#' + id);
const icons = {
  single:'<rect x="4" y="4" width="16" height="16" rx="4"/><circle cx="12" cy="12" r="2"/>',
  multi:'<rect x="3" y="3" width="8" height="10" rx="2"/><rect x="14" y="3" width="7" height="5" rx="2"/><rect x="14" y="11" width="7" height="10" rx="2"/><rect x="3" y="16" width="8" height="5" rx="2"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-9v.25"/>',
  camera:'<path d="M4 6.8h3L9 4h6l2 2.8h3a2 2 0 0 1 2 2V18a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V8.8a2 2 0 0 1 2-2Z"/><circle cx="12" cy="13" r="4"/>',
  image:'<rect x="3" y="3" width="18" height="18" rx="4"/><circle cx="9" cy="9" r="2"/><path d="m4 18 5-5 3 3 4-5 5 5"/>',
  plus:'<path d="M12 5v14M5 12h14"/>',
  upload:'<path d="M12 16V3m-5 5 5-5 5 5M4 14v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/>',
  refresh:'<path d="M4 10a8 8 0 0 1 14-4l2 2m0-5v5h-5m5 6a8 8 0 0 1-14 4l-2-2m0 5v-5h5"/>',
  back:'<path d="M3 12h18M10 5l-7 7 7 7"/>',
  close:'<path d="m6 6 12 12M6 18 18 6"/>',
  lock:'<rect x="5" y="10" width="14" height="11" rx="3"/><path d="M8 10V7a4 4 0 0 1 8 0v3m-4 4v3"/>',
  bin:'<path d="M3 6h18M5 6l1 14a1 1 0 0 0 1 1h10a1 1 0 0 0 1-1l1-14M9 6V3h6v3m-5 4v7m4-7v7"/>',
  warning:'<path d="M10 4a2.3 2.3 0 0 1 4 0l8 14a2 2 0 0 1-2 3H4a2 2 0 0 1-2-3zM12 9v4m0 3v.2"/>'
};
function icon(name) {
  return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'+icons[name]+'</svg>';
}
element.querySelectorAll('[data-icon]').forEach(i => i.innerHTML = icon(i.dataset.icon));
const guide = {
  plastic: ['Nhựa','Tái chế','Đổ hết chất lỏng, làm sạch và để ráo. Kiểm tra điểm thu gom có nhận loại nhựa này, nhất là túi và màng mỏng.','bag'],
  'food organics': ['Thức ăn thừa','Hữu cơ','Tách túi, hộp và dụng cụ ăn. Bỏ phần thức ăn vào thùng hữu cơ nếu có thu gom riêng.','food'],
  glass: ['Thủy tinh','Tái chế','Để riêng chai, lọ rỗng. Không nhặt mảnh vỡ bằng tay trần. Hỏi nơi thu gom về cách đóng gói đồ vỡ.','bottle'],
  metal: ['Kim loại','Tái chế','Để lon sạch và ráo. Tách riêng pin, bình xịt và vật sắc nhọn để xử lý theo hướng dẫn tại địa phương.','can'],
  paper: ['Giấy','Tái chế','Giữ giấy khô, tháo phần nilon và băng dính. Giấy thấm dầu hoặc thức ăn thường cần để riêng.','paper'],
  cardboard: ['Bìa các tông','Tái chế','Gỡ băng dính, gấp phẳng và giữ khô. Tách phần bị ướt hoặc dính thức ăn.','box'],
  vegetation: ['Cành lá','Hữu cơ','Bỏ dây buộc và túi nhựa. Gom riêng lá và cành nhỏ nếu địa phương có thu nhận rác xanh.','leaf'],
  'textile trash': ['Vải và quần áo','Khác','Đồ còn dùng được có thể giặt sạch và tặng lại. Gửi vải hỏng đến điểm nhận dệt may nếu có.','cloth'],
  'miscellaneous trash': ['Rác hỗn hợp','Khác','Tách phần có thể tái chế nếu an toàn. Pin, hóa chất và thiết bị điện cần được thu gom riêng.','other']
};
const examples = [
  ['food','Vỏ quả'],['can','Lon nước'],['bag','Túi nhựa'],['paper','Giấy báo'],['bottle','Chai thủy tinh'],['leaf','Cành lá'],
  ['cloth','Vải vụn'],['box','Vỏ hộp'],['foil','Giấy bạc'],['other','Bàn chải'],['glass','Lọ thủy tinh'],['cardboard','Bìa cũ']
];
const sampleURL = id => './gom-assets/samples/' + id + '.jpg';
const percent = n => (n * 100).toLocaleString('vi-VN', {maximumFractionDigits:1}) + '%';
let page = 0, requestId = 0, videoStream = null, heatCaption = '', lastCaption = '';
let multi = false, detection = null, lastFile = null;
const singleIntro = $('introText').textContent;
const singleHint = $('modeHint').textContent;
function changeMode(next) {
  if (multi === next) return;
  multi = next;
  $('single').setAttribute('aria-pressed', String(!multi));
  $('multi').setAttribute('aria-pressed', String(multi));
  $('introText').textContent = multi
    ? 'Chụp hoặc tải ảnh để đếm thử. Chưa hỗ trợ vải và cành lá.' : singleIntro;
  $('modeHint').textContent = multi ? 'Khoanh vùng và đếm từng loại rác' : singleHint;
  $('resultTitle').textContent = multi ? 'Kết quả phát hiện' : 'Kết quả phân loại';
  const file = lastFile;
  reset();
  if (file) start(file, lastCaption);
}
$('single').onclick = () => changeMode(false);
$('multi').onclick = () => changeMode(true);
const sampleGrid = () => {
  $('gallery').replaceChildren();
  for (const [id,name] of examples.slice(page * 6, page * 6 + 6)) {
    const b = document.createElement('button');
    b.innerHTML = '<img alt="" src="' + sampleURL(id) + '"><span>' + name + '</span>';
    b.setAttribute('aria-label', 'Thử ảnh ' + name);
    b.onclick = async () => {
      const idAtClick = ++requestId;
      try {
        const response = await fetch(sampleURL(id));
        if (!response.ok) throw Error();
        const file = await response.blob();
        if (idAtClick === requestId) start(file, 'Ảnh mẫu RealWaste · ' + name);
      } catch { if (idAtClick === requestId) fail('Không mở được ảnh mẫu. Hãy tải lại trang.'); }
    };
    $('gallery').append(b);
  }
};
$('shuffle').onclick = () => { page = 1 - page; sampleGrid(); };
sampleGrid();
function showMap(active) {
  $('heat').hidden = !active;
  $('photo').hidden = active;
  $('camMap').setAttribute('aria-pressed',String(active));
  $('original').setAttribute('aria-pressed',String(!active));
  $('caption').textContent = active ? heatCaption : lastCaption;
}
$('camMap').onclick = () => showMap(true);
$('original').onclick = () => showMap(false);
function reset() {
  ++requestId;
  lastFile = detection = null;
  for (const id of ['results','preview','switch','reset','feedback','boxes','sensitivity']) $(id).hidden = true;
  $('drop').hidden = false;
  $('tips').hidden = !multi;
  $('examples').hidden = multi;
  for (const id of ['photo','heat']) $(id).removeAttribute('src');
  $('workspace').classList.remove('hasImage');
  $('summary').replaceChildren();
  $('file').value = '';
  $('hero').hidden = false;
}
function fail(message) {
  reset();
  $('feedback').textContent = message;
  $('feedback').hidden = false;
}
$('reset').onclick = () => { reset(); $('pick').focus({preventScroll:true}); };
function render(result) {
  const [best] = result.top3;
  const [label,bin,tip] = guide[best.label];
  $('timing').textContent = result.elapsed_ms + ' ms';
  const headline = result.uncertain ? 'Chưa chắc chắn' : label;
  const desc = result.quality || ('Điểm cao nhất dưới ngưỡng ' + percent(result.threshold) + '. Hãy chụp gần hơn, đủ sáng và chỉ để một vật trong ảnh.');
  const advice = result.uncertain
    ? '<div class="advice warn"><b>' + icon('warning') + ' Cần kiểm tra lại</b><p>' + desc + '</p></div>'
    : '<div class="advice"><b>' + icon('bin') + ' Nhóm ' + bin.toLowerCase() + '</b><p>' + tip + '</p></div>';
  const bars = result.top3.map(({label,score}) =>
    '<div class="score"><span>' + guide[label][0] + '</span><strong>' + percent(score) + '</strong><div><i style="width:' + (score * 100) + '%"></i></div></div>').join('');
  $('summary').innerHTML = '<h3>' + headline + '</h3>' + advice + '<h4>Ba dự đoán cao nhất</h4>' + bars +
    '<p class="note">Điểm thể hiện mức ưu tiên giữa 9 loại rác. Vật ngoài danh sách vẫn có thể nhận điểm cao.</p>';
  heatCaption = 'Grad-CAM trung bình của 18 lượt xem cho lớp “' + label + '”. Vùng nóng không thể hiện đường viền vật.';
  $('heat').src = result.heatmap;
  $('switch').hidden = !result.heatmap;
}
async function start(file, caption) {
  if (!file) return;
  const current = ++requestId;
  if (!['image/jpeg','image/webp','image/png'].includes(file.type)) return fail('Định dạng chưa hỗ trợ. Hãy chọn ảnh JPG, PNG hoặc WebP.');
  if (file.size > 10 * 1024 * 1024) return fail('Ảnh vượt quá 10 MB. Hãy chọn ảnh nhỏ hơn.');
  try {
    const data = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = reject;
      reader.readAsDataURL(file);
    });
    if (current !== requestId) return;
    lastFile = file;
    $('photo').src = data;
    lastCaption = caption;
    showMap(false);
    for (const id of ['examples','tips','drop','feedback','switch','hero']) $(id).hidden = true;
    for (const id of ['preview','results','reset']) $(id).hidden = false;
    $('workspace').classList.add('hasImage');
    $('timing').textContent = '';
    $('summary').innerHTML = '<div class="loader"><i></i>Đang phân tích ảnh… Lần đầu cần tải mô hình.</div>';
    window.scrollTo({top:0,behavior:'instant'});
    const result = await (multi ? detector.detect(data) : server.classify(data));
    if (current !== requestId) return;
    if (result.error) return fail(result.error);
    if (multi) {
      detection = result;
      $('timing').textContent = result.elapsed_ms + ' ms';
      $('threshold').value = result.threshold;
      $('sensitivity').hidden = false;
      renderDetections();
    } else render(result);
  } catch (err) {
    if (current === requestId) fail(multi
      ? 'Không chạy được mô hình phát hiện. Hãy kiểm tra kết nối, tải lại trang hoặc chọn “Một vật”.'
      : 'Không tải hoặc chạy được đủ ba mô hình. Kiểm tra kết nối rồi chọn lại ảnh.');
  }
}
$('pick').onclick = () => $('file').click();
$('file').onchange = e => start(e.target.files[0], 'Ảnh từ thiết bị của bạn');
for (const type of ['dragenter','dragover','dragleave','drop']) {
  $('drop').addEventListener(type, e => {
    e.preventDefault();
    $('drop').classList.toggle('drag', ['dragenter','dragover'].includes(type));
    if (type === 'drop') start(e.dataTransfer.files[0], 'Ảnh từ thiết bị của bạn');
  });
}
function switchPage(guideActive) {
  $('guidePage').hidden = !guideActive;
  $('sortPage').hidden = guideActive;
  $('guideNav').setAttribute('aria-current',guideActive ? 'page' : 'false');
  $('sortNav').setAttribute('aria-current',guideActive ? 'false' : 'page');
  window.scrollTo(0,0);
}
$('sortNav').onclick = () => switchPage(false);
$('guideNav').onclick = () => switchPage(true);
$('home').onclick = () => { reset(); switchPage(false); };
function filterBy(group) {
  $('materials').replaceChildren();
  for (const [label,bin,tip,id] of Object.values(guide)) {
    if (group !== 'Tất cả' && group !== bin) continue;
    const row = document.createElement('article');
    row.innerHTML = '<img alt="" src="'+sampleURL(id)+'"><div><small>'+bin+'</small><h3>'+label+'</h3><p>'+tip+'</p></div>';
    $('materials').append(row);
  }
  for (const b of $('filters').children) b.setAttribute('aria-pressed',String(b.textContent===group));
}
for (const group of ['Tất cả','Tái chế','Hữu cơ','Khác']) {
  const b = document.createElement('button');
  b.textContent = group;
  b.onclick = () => filterBy(group);
  $('filters').append(b);
}
filterBy('Tất cả');
function openDialog(title) {
  $('dialogTitle').textContent = title;
  $('dialogBody').replaceChildren();
  $('capture').hidden = true;
  $('modal').showModal();
}
function stopStream() {
  if (videoStream) videoStream.getTracks().forEach(track => track.stop());
  videoStream = null;
  $('video').srcObject = null;
  $('snap').disabled = true;
}
$('modal').onclose = stopStream;
$('closeDialog').onclick = () => $('modal').close();
window.addEventListener('pagehide',stopStream);
$('camera').onclick = async () => {
  const title = multi ? 'Chụp nhiều vật' : 'Chụp một món đồ';
  openDialog(title);
  $('dialogBody').textContent = 'Đang chờ quyền sử dụng camera…';
  try {
    const stream = await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:'environment'}},audio:false});
    if (!$('modal').open || $('dialogTitle').textContent !== title) {
      stream.getTracks().forEach(t => t.stop()); return;
    }
    videoStream = stream;
    $('capture').hidden = false;
    $('video').onloadeddata = () => { $('snap').disabled = false; };
    $('video').srcObject = stream;
    $('dialogBody').textContent = multi ? 'Để các vật trong khung hình, tránh để lộ thông tin riêng tư.'
      : 'Đặt một vật ở giữa khung hình, tránh để lộ thông tin riêng tư.';
  } catch {
    if ($('dialogTitle').textContent === title)
      $('dialogBody').textContent = 'Không mở được camera. Hãy kiểm tra quyền camera của trình duyệt hoặc đóng hộp này và chọn “Tải ảnh lên”.';
  }
};
$('snap').onclick = () => {
  const canvas = document.createElement('canvas');
  canvas.width = $('video').videoWidth;
  canvas.height = $('video').videoHeight;
  canvas.getContext('2d').drawImage($('video'),0,0);
  canvas.toBlob(file => start(file,'Ảnh chụp từ camera'), 'image/jpeg', 0.94);
  $('modal').close();
};
$('about').onclick = async () => {
  openDialog('Về mô hình');
  if (multi) {
    $('dialogBody').innerHTML =
      '<p><strong>Phát hiện nhiều vật</strong> dự đoán vị trí và loại rác cho từng vật trong ảnh. Khung bao là vùng ước lượng quanh vật.</p>'+
      '<p>Gom giữ lại khung có điểm cao hơn khi hai khung cùng loại chồng lên nhau nhiều. Thanh điều chỉnh chỉ thay đổi mức điểm tối thiểu để hiển thị và đếm.</p>'+
      '<p>Điểm không đảm bảo dự đoán đúng. Mô hình thử nghiệm dễ bỏ sót vật nhỏ, vật bị che khuất và loại rác có ít ảnh huấn luyện.</p>';
    return;
  }
  $('dialogBody').textContent = 'Đang đọc thông tin…';
  try {
    const m = await server.information();
    if ($('dialogTitle').textContent !== 'Về mô hình') return;
    if (m.error) { $('dialogBody').textContent = m.error; return; }
    const metric=x=>(100*x).toFixed(3).replace('.',',')+'%';
    $('dialogBody').innerHTML =
      '<p>Gom kết hợp <strong>ba mạng EfficientNet-B0</strong> đã tinh chỉnh trên '+m.train_count.toLocaleString('vi-VN')+' ảnh RealWaste thuộc 9 loại rác. Mỗi mạng xem ảnh gốc và ảnh lật ngang ở ba kích thước 224, 256 và 288 pixel. Gom lấy trung bình xác suất của cả 18 lượt.</p>'+
      '<p>Trên '+m.val_count+' ảnh chọn mô hình (validation), Macro-F1 đạt <strong>'+metric(m.val_macro_f1)+'</strong> và tỉ lệ đúng đạt '+metric(m.val_accuracy)+'. Macro-F1 cho mỗi loại rác trọng số ngang nhau.</p>'+
      '<p>Trên '+m.test_count+' ảnh kiểm tra độc lập (test), Macro-F1 đạt <strong>'+metric(m.test_macro_f1)+'</strong> và tỉ lệ đúng đạt '+metric(m.test_accuracy)+'.</p>'+
      '<p>Nếu điểm cao nhất dưới '+percent(m.threshold)+' hoặc ảnh thiếu chi tiết, Gom sẽ báo <strong>chưa chắc chắn</strong>. Điểm này không đảm bảo kết quả đúng.</p>'+
      '<p><strong>Grad-CAM</strong> tô vùng ảnh ủng hộ lớp được chọn. Gom lấy trung bình 18 bản đồ sau khi đưa về cùng chiều. Đây là cách tổng hợp từng lượt, không đo trực tiếp độ nhạy của xác suất cuối.</p>'+
      '<p>Mỗi ảnh chỉ nên có một vật. Cách thu gom còn phụ thuộc vào độ sạch, chất liệu và quy định địa phương.</p>';
  } catch { $('dialogBody').textContent = 'Chưa đọc được thông tin mô hình. Hãy thử lại.'; }
};

const colors = {
  cardboard:'#805000','food organics':'#ad390e',glass:'#08568d',metal:'#6437aa',
  'miscellaneous trash':'#514950',paper:'#993a72',plastic:'#00694c',
  'textile trash':'#7e2738',vegetation:'#527000'
};
function visibleItems() {
  return detection.items.filter(box => box.score >= $('threshold').valueAsNumber);
}

// Lớp phủ phải tính cả khoảng đệm của ảnh dọc hoặc ngang trong khung object-fit:contain.
function drawBoxes() {
  if (!detection) return;
  const overlay = $('boxes'), frame = $('frame');
  const width = frame.clientWidth, height = frame.clientHeight;
  if (!width || !height) return;
  const scale = Math.min(width / detection.width, height / detection.height);
  const w = detection.width * scale, h = detection.height * scale;
  const dx = (width-w)/2, dy = (height-h)/2;
  const ratio = window.devicePixelRatio || 1;
  overlay.hidden = false;
  overlay.width = Math.round(width * ratio);
  overlay.height = Math.round(height * ratio);
  const ctx = overlay.getContext('2d');
  ctx.scale(ratio,ratio);
  ctx.font = '600 12px "Be Vietnam Pro", sans-serif';
  const labels = [];
  for (const box of visibleItems()) {
    const x = dx+w*box.x1, y = dy+h*box.y1;
    const bw = w*(box.x2-box.x1), bh = h*(box.y2-box.y1);
    const fill = colors[box.label];
    ctx.lineWidth = 4;
    ctx.strokeStyle = '#fff';
    ctx.strokeRect(x,y,bw,bh);
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = fill;
    ctx.strokeRect(x,y,bw,bh);
    const name = guide[box.label][0] + ' ' + percent(box.score);
    const tw = Math.ceil(ctx.measureText(name).width)+14;
    const left = Math.max(6,Math.min(width-tw-6, x));
    const positions = [y-22,y,y+bh,y+bh-22].filter(t => t>=5 && t+22<height-5);
    const top = positions.find(t => labels.every(l =>
      left+tw < l.x || left > l.x+l.tw || Math.abs(t-l.y)>22)) ?? positions[0] ?? 5;
    labels.push({x:left,y:top,tw,fill,name});
  }
  for (const {x,y,tw,fill,name} of labels.reverse()) {
    ctx.fillStyle = fill;
    ctx.fillRect(x,y,tw,22);
    ctx.fillStyle = 'white';
    ctx.fillText(name,x+7,y+15);
  }
}
function renderDetections() {
  if (!detection) return;
  const items = visibleItems(), groups = new Map();
  $('cutoff').textContent = percent($('threshold').valueAsNumber);
  $('threshold').setAttribute('aria-valuetext', $('cutoff').textContent);
  for (const item of items) {
    if (!groups.has(item.label)) groups.set(item.label,[]);
    groups.get(item.label).push(percent(item.score));
  }
  const rows = Array.from(groups, ([label, scores]) =>
    '<div class="countRow"><b><i style="background:'+colors[label]+'"></i>'+guide[label][0]+'</b>'+
    '<strong>'+scores.length+' vật</strong><small>Điểm từng vật · '+scores.join(' · ')+'</small></div>');
  $('summary').innerHTML = items.length
    ? '<h3>'+items.length+' vật · '+groups.size+' loại</h3>'+rows.join('')+
      '<p class="note">Số đếm dựa trên khung dự đoán. Mô hình còn bỏ sót nhiều vật và có thể đếm trùng.</p>'
    : '<h4>Chưa thấy vật nào đạt ngưỡng</h4><p class="note">Thử hạ ngưỡng hoặc chụp gần hơn ở nơi đủ sáng. Ảnh vẫn có thể chứa rác.</p>';
  drawBoxes();
}
$('threshold').oninput = renderDetections;
new ResizeObserver(drawBoxes).observe($('frame'));
