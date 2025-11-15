const form = document.getElementById('uploadForm');
const preview = document.getElementById('preview');
const results = document.getElementById('results');
form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const f = document.getElementById('imageInput').files[0];
    if(!f){ alert('Please select an image'); return; }
    preview.innerHTML = '';
    const img = document.createElement('img');
    img.src = URL.createObjectURL(f);
    preview.appendChild(img);
    const fd = new FormData();
    fd.append('image', f);
    results.innerHTML = 'Searching...';
    const res = await fetch('/search', { method: 'POST', body: fd });
    if(!res.ok){ results.innerText = 'Error: ' + (await res.json()).error; return; }
    const data = await res.json();
    if(data.results.length===0){ results.innerText='No matches found.'; return; }
    results.innerHTML = '';
    data.results.forEach(r => {
        const div = document.createElement('div');
        div.className='result-item';
        const imgEl = document.createElement('img');
        imgEl.src = '/data/images/' + r.image;
        const meta = document.createElement('div');
        meta.innerHTML = '<div><strong>' + r.image + '</strong></div><div>score: ' + r.score.toFixed(4) + '</div>';
        div.appendChild(imgEl);
        div.appendChild(meta);
        results.appendChild(div);
    });
});
