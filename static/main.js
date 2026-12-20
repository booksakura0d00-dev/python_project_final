const el = id => document.getElementById(id);
const groups = {all: "全部图库", demo: "课程图库", custom: "自建图库"};
const number = id => String(id).padStart(2, "0");
let rows = [];
let mode = "text";
let selected = null;
let previewURL = null;
let results = null;
let busy = false;

function message(value) {
  el("error").textContent = value;
  el("error").hidden = !value;
}

function setMode(next) {
  mode = next;
  el("byText").setAttribute("aria-pressed", next === "text");
  el("byImage").setAttribute("aria-pressed", next === "image");
  el("textInput").hidden = el("examples").hidden = next !== "text";
  el("drop").hidden = el("tip").hidden = next !== "image";
  showGallery();
}

function selectImage(source) {
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = null;
  selected = null;
  el("filename").textContent = "选择或拖入一张图片";
  el("preview").hidden = true;
  showGallery();
  if (source instanceof File) {
    if (source.size > 10 * 1024 * 1024) return message("请选择 10 MB 以内的图片。");
    previewURL = URL.createObjectURL(source);
    el("filename").textContent = source.name;
  } else {
    el("filename").textContent = "图库照片 " + number(source);
  }
  selected = source;
  el("preview").src = previewURL || "/photos/" + source;
  el("preview").hidden = false;
}

function details(row) {
  el("large").src = "/photos/" + row.id;
  el("large").alt = row.caption;
  el("title").textContent = row.headline;
  el("caption").textContent = row.caption;
  el("meta").textContent = [groups[row.group], number(row.id), row.credit].filter(Boolean).join(" · ");
  el("use").onclick = () => {
    el("details").close();
    setMode("image");
    selectImage(row.id);
    window.scrollTo({top: 0});
    runSearch();
  };
  el("details").showModal();
}

function card(row, score) {
  const node = el("card").content.firstElementChild.cloneNode(true);
  const image = node.querySelector("img");
  image.src = "/photos/" + row.id;
  image.alt = row.caption;
  node.querySelector(".id").textContent = "#" + number(row.id);
  if (score !== undefined) {
    const label = node.querySelector(".score");
    label.hidden = false;
    label.textContent = score.toFixed(3);
  }
  const textFirst = mode === "image" && score !== undefined;
  node.querySelector("strong").textContent = textFirst ? row.caption : row.headline;
  node.querySelector("p").textContent = textFirst ? row.headline : row.caption;
  node.onclick = () => details(row);
  return node;
}

function showGallery() {
  message("");
  results = null;
  el("summary").hidden = el("more").hidden = el("limit").hidden = el("back").hidden = true;
  el("heading").textContent = "浏览图库";
  const scope = el("group").value;
  const visible = rows.filter(row => scope === "all" || row.group === scope);
  el("count").textContent = visible.length + " 张照片";
  el("gallery").classList.remove("matches");
  el("gallery").replaceChildren(...visible.map(row => card(row)));
}

function showResults() {
  const count = Number(el("limit").value) || results.ranked.length;
  const matches = results.ranked.slice(0, count);
  el("heading").textContent = "检索结果";
  el("count").textContent = "显示 " + matches.length + " / " + results.ranked.length;
  el("back").hidden = el("limit").hidden = el("summary").hidden = false;
  el("more").hidden = matches.length < 2;
  const [best, ...rest] = matches.map(match => card(rows[match.id - 1], match.score));
  el("winner").replaceChildren(best);
  el("gallery").classList.add("matches");
  el("gallery").replaceChildren(...rest);
  el("plot").src = "data:image/png;base64," + results.chart;
  el("plot").alt = results.ranked.map(m => number(m.id) + " " + m.score.toFixed(3)).join("，");
}

function loading(value) {
  busy = value;
  for (const node of document.querySelectorAll("main button, input, select")) {
    node.disabled = value;
  }
  el("submit").textContent = value ? "检索中…" : "搜索";
}

async function runSearch() {
  if (busy) return;
  const body = new FormData();
  body.set("group", el("group").value);
  if (mode === "text") {
    const query = el("query").value.trim();
    if (!query) return message("请输入一段英文描述。");
    body.set("text", query);
  } else {
    if (!selected) return message("请先选择一张图片。");
    body.set(selected instanceof File ? "image" : "number", selected);
  }
  loading(true);
  message("");
  try {
    const response = await fetch("/api/search", {method:"POST", body});
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "请检查查询内容。");
    results = data;
    showResults();
  } catch (error) {
    showGallery();
    message(error.message);
  } finally {
    loading(false);
  }
}

el("byText").onclick = () => setMode("text");
el("byImage").onclick = () => setMode("image");
el("form").onsubmit = event => {
  event.preventDefault();
  runSearch();
};
el("query").oninput = () => {
  if (results) showGallery();
  message("");
};
el("examples").onclick = event => {
  if (event.target.tagName === "BUTTON") {
    el("query").value = event.target.textContent;
    runSearch();
  }
};
el("upload").onchange = event => {
  const file = event.target.files[0];
  if (file) selectImage(file);
  event.target.value = "";
};
el("drop").ondragover = event => {
  event.preventDefault();
  el("drop").classList.add("active");
};
el("drop").ondragleave = () => el("drop").classList.remove("active");
el("drop").ondrop = event => {
  event.preventDefault();
  el("drop").classList.remove("active");
  if (!busy && event.dataTransfer.files.length) selectImage(event.dataTransfer.files[0]);
};
el("back").onclick = showGallery;
el("close").onclick = () => el("details").close();
el("group").onchange = () => results ? runSearch() : showGallery();
el("limit").onchange = showResults;

async function loadGallery() {
  try {
    const response = await fetch("/api/gallery");
    if (!response.ok) throw new Error();
    rows = await response.json();
    for (const [key, label] of Object.entries(groups)) {
      const count = rows.filter(r => key === "all" || r.group === key).length;
      if (count) el("group").add(new Option(label + " (" + count + ")", key));
    }
    el("status").hidden = true;
    showGallery();
    el("submit").disabled = false;
  } catch {
    el("status").textContent = "读取图库失败，请确认服务正在运行并刷新页面。";
  }
}
loadGallery();
