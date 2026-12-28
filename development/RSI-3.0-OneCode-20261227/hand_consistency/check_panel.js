// Exercise the static page's rendering functions with a minimal DOM fixture.
const vm = require("node:vm");
const fs = require("node:fs");
const assert = require("node:assert/strict");
const path = require("node:path");
const filename = process.argv[2];
const markup = fs.readFileSync(filename, "utf8");
const content = markup.match(/<script>([\s\S]+)<\/script>/)[1];
const nodes = new Map();
for (const k of ["stats","meta","detail","filters","runlist"]) {
  const element = {id:k, value:"all", innerHTML:"",buttons:[],
    querySelectorAll(name) {
      assert.equal(name,"button");
      this.buttons=[...this.innerHTML.matchAll(/data-slot="(h\d+)"/g)].map(m=>({dataset:{slot:m[1]}}));
      return this.buttons;
    }};
  nodes.set(k,element);
}
const context = vm.createContext({document:{getElementById:k=>nodes.get(k)}});
vm.runInContext(content,context,{timeout:1200});
const list=nodes.get("runlist");
const detail=nodes.get("detail");
const select=nodes.get("filters");
const verify=html=>{
  assert(!html.includes("undefined")&&!html.includes("NaN"));
  for (const link of html.matchAll(/href="([^"]*)"/g)) {
    const p=path.resolve(path.dirname(filename),link[1]);
    assert(p.startsWith(path.dirname(path.resolve(filename))+path.sep));
    assert(fs.existsSync(p),link[1]);
  }
};
const result = {};
for(const f of ["all","coverage","motion","oven","terminal"]) {
  select.value=f;
  select.onchange();
  result[f]=list.buttons.length;
  for(const btn of [...list.buttons]) {
    btn.onclick();
    assert(detail.innerHTML.includes(btn.dataset.slot+" · "));
    if(f==="terminal")assert(detail.innerHTML.includes("右手整段可见性"));
    verify(detail.innerHTML);
  }
}
verify(markup.split("<script>")[0]);
assert(result.all>=result.oven);
console.log(result);
