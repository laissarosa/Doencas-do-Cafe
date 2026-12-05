const $ = (s) => document.querySelector(s);
const esc = (t) => String(t).replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct = (x) => Math.round(x * 100) + '%';
const MAX = 12;
let servidor = localStorage.getItem('servidor') || '';
let fila = [], ocupado = false;
$('#servidor').value = servidor;
if (!servidor) $('#det').open = true;

function endereco(v) { v = v.trim().replace(/\/+$/, ''); return v && !/^https?:\/\//.test(v) ? 'http://' + v : v; }
function erro(msg) { const e = $('#erro'); e.textContent = msg || ''; e.hidden = !msg; }

async function pedir(caminho, opcoes = {}, limite = 15000) {
  const ctl = new AbortController(), t = setTimeout(() => ctl.abort(), limite);
  try { return await fetch(servidor + caminho, { ...opcoes, signal: ctl.signal }); }
  catch (e) { throw new Error(e.name === 'AbortError' ? 'O servidor demorou demais para responder.' : 'Não consegui falar com o servidor. Confira o endereço, o Wi-Fi e se o computador está com a API ligada.'); }
  finally { clearTimeout(t); }
}
$('#salvar').onclick = async () => {
  servidor = endereco($('#servidor').value); $('#servidor').value = servidor;
  localStorage.setItem('servidor', servidor); $('#status').textContent = 'Testando...';
  try { const r = await pedir('/api/ping', {}, 6000); $('#status').textContent = r.ok ? 'Conectado ao servidor.' : 'O servidor respondeu com erro ' + r.status + '.'; }
  catch (e) { $('#status').textContent = e.message; }
};

// ---- fotos
function reduzir(bmp, lado, q) {
  const f = Math.min(1, lado / Math.max(bmp.width, bmp.height)), c = document.createElement('canvas');
  c.width = Math.round(bmp.width * f); c.height = Math.round(bmp.height * f);
  c.getContext('2d').drawImage(bmp, 0, 0, c.width, c.height);
  return c.toDataURL('image/jpeg', q);
}
const carregarImg = (src) => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => no(new Error('imagem inválida')); i.src = src; });
async function itemDe(nome, fonte) {
  const bmp = await createImageBitmap(fonte);
  return { nome, b64: reduzir(bmp, 1600, 0.85).split(',')[1], mini: reduzir(bmp, 160, 0.7) };
}
function desenharFila() {
  $('#minis').innerHTML = fila.map((f) => `<div class="mini"><img alt="" src="${f.mini}"><span>${esc(f.nome)}</span></div>`).join('');
  $('#escolher').textContent = fila.length ? 'Trocar as fotos' : 'Escolha as fotos';
  $('#contagem').textContent = fila.length ? (fila.length === 1 ? '1 foto pronta para analisar.' : fila.length + ' fotos prontas para analisar.') : '';
  $('#analisar').disabled = ocupado || !fila.length;
  $('#camera').disabled = ocupado;
}
function esperarArquivos(input) {
  return new Promise((ok) => { input.onchange = () => { const l = [...input.files]; input.value = ''; ok(l); }; input.click(); });
}
$('#escolher').onclick = async () => {
  erro('');
  const arqs = await esperarArquivos($('#arquivo'));
  if (!arqs.length) return;
  if (arqs.length > MAX) erro(`Foram escolhidas ${arqs.length} fotos; vou analisar só as ${MAX} primeiras.`);
  try { fila = await Promise.all(arqs.slice(0, MAX).map((f) => itemDe(f.name, f))); }
  catch (e) { erro('Não consegui abrir uma das fotos: ' + e.message); }
  desenharFila();
};
$('#camera').onclick = async () => {
  erro('');
  if (fila.length >= MAX) { erro(`Já há ${MAX} fotos na lista.`); return; }
  try {
    let item;
    if (window.cordova && navigator.camera) {
      const b64 = await new Promise((ok, no) => navigator.camera.getPicture(ok, no, { quality: 80,
        destinationType: Camera.DestinationType.DATA_URL, encodingType: Camera.EncodingType.JPEG,
        sourceType: Camera.PictureSourceType.CAMERA, targetWidth: 1600, targetHeight: 1600, correctOrientation: true }));
      item = await itemDe('foto-' + new Date().toTimeString().slice(0, 5).replace(':', 'h') + '.jpg', await carregarImg('data:image/jpeg;base64,' + b64));
    } else {
      const [f] = await esperarArquivos($('#arquivo-camera'));
      if (!f) return;
      item = await itemDe(f.name, f);
    }
    fila.push(item);
  } catch (e) { if (!/cancel|no image|no camera|selection/i.test(String(e))) erro('Não consegui abrir a foto: ' + e); }
  desenharFila();
};

// ---- análise
$('#analisar').onclick = async () => {
  if (!servidor) { $('#det').open = true; erro('Informe o endereço do servidor e toque em Testar.'); return; }
  erro(''); ocupado = true; desenharFila(); $('#resultados').innerHTML = '';
  const cont = { saudavel: 0, doenca: 0, incerto: 0, falha: 0 };
  for (let i = 0; i < fila.length; i++) {
    const f = fila[i], c = $('#carregando');
    c.hidden = false; c.textContent = `Analisando ${i + 1} de ${fila.length}... a primeira foto demora mais, pois os modelos são carregados.`;
    try {
      const r = await pedir('/api/analisar', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ imagem: f.b64 }) }, 240000);
      const d = await r.json().catch(() => ({ erro: 'Resposta inválida do servidor.' }));
      if (!r.ok) throw new Error(d.erro || 'Erro ' + r.status);
      cont[d.incerto ? 'incerto' : d.doenca ? 'doenca' : 'saudavel']++;
      $('#resultados').insertAdjacentHTML('beforeend', cartao(f.nome, d));
      if (d.rodape) $('#rodape').textContent = d.rodape;
    } catch (e) {
      cont.falha++;
      $('#resultados').insertAdjacentHTML('beforeend', `<article class="res"><div class="corpo"><p class="arq">${esc(f.nome)}</p><p class="aviso">Não analisei este arquivo: ${esc(e.message)}</p></div></article>`);
    }
  }
  if (fila.length > 1) $('#resultados').insertAdjacentHTML('afterbegin', `<p class="resumo">${cont.saudavel} saudável(is) · ${cont.doenca} com doença · ${cont.incerto} incerta(s)${cont.falha ? ' · ' + cont.falha + ' falha(s)' : ''}</p>`);
  $('#carregando').hidden = true; ocupado = false; desenharFila();
};

function linha(nome, p, extra = '', cls = '', limiar = null) {
  return `<div class="lin"><div class="n"><span>${esc(nome)}${extra}</span><span>${pct(p)}</span></div><div class="barra ${cls}"><i style="width:${Math.round(p * 100)}%"></i>${limiar === null ? '' : `<u style="left:${Math.round(limiar * 100)}%"></u>`}</div></div>`;
}
function cartao(nome, r) {
  const cls = r.incerto ? 'incerto' : r.doenca ? 'doenca' : '';
  const selo = r.incerto ? '? Incerto' : r.doenca ? 'Doença' : '✓ Saudável';
  let h = `<article class="res"><img alt="Folha com os círculos do Hough" src="${r.imagem}"><div class="corpo">`;
  h += '<div class="leg"><span class="contorno" style="--c:#fff">folha</span>' + r.legenda.map((l) => `<span style="--c:${esc(l.cor)}">${esc(l.nome)}</span>`).join('') + '</div>';
  h += `<p class="peq">${r.n_circulos} círculo(s) candidato(s) à lesão. Contorno branco: a folha encontrada. Cor de cada círculo: a classe com que ele mais se parece.</p><hr class="sep">`;
  h += `<p class="arq">${esc(nome)}</p><div class="selo ${cls}">${selo}</div>`;
  if (r.incerto) h += `<p class="palpite">Palpite: ${esc(r.resposta)} (${pct(r.p_resposta)}). Nem saudável nem doença passa de ${pct(r.limite)}.</p>`;
  h += linha('Saudável', r.p_saudavel) + linha('Doença', r.p_doenca, '', 'l');
  if (r.doenca && r.doencas) {
    h += '<h3>Quais doenças</h3>' + r.doencas.map((d) => linha(d.nome, d.p, d.provavel ? '<span class="tag">provável</span>' : '', 'l', d.limiar)).join('');
    h += `<p class="peq">A linha marca o limiar de cada doença.${r.com_convnext ? '' : ' Sem a ConvNeXt-Tiny: só as árvores.'}</p>`;
  }
  if (r.severidade) {
    const s = r.severidade;
    h += `<h3>Severidade: ${esc(s.nome)}</h3><div class="sev">` + s.niveis.map((n, i) => `<div class="${i === s.nivel ? 'on' : ''}">${esc(n.nome)}<small>${esc(n.faixa)}</small></div>`).join('') +
         `</div><p class="peq">Área da folha com lesão: ${(s.area * 100).toFixed(1)}%.</p>`;
  }
  if (r.aviso) h += `<p class="peq" style="margin-top:8px">Aviso: ${esc(r.aviso)}</p>`;
  return h + '</div></article>';
}
