// snapshot.js — DOM → flat ref-annotated tree for small models
// Run this in the page context to extract a structured view.

function buildTree(node, parentId = null) {
  const id = Math.random().toString(36).substr(2, 9);
  const result = {
    id,
    tag: node.tagName.toLowerCase(),
    text: node.textContent?.trim().substring(0, 200) || '',
    attrs: {},
    children: [],
    ref: node.id || null,
  };
  // Capture useful attributes (id, class, src, href, etc.)
  for (const attr of node.attributes) {
    if (['id', 'class', 'src', 'href', 'title', 'alt'].includes(attr.name)) {
      result.attrs[attr.name] = attr.value;
    }
  }
  if (parentId) {
    return { parent: parentId, child: id };
  }
  // Walk children recursively
  const walker = document.createTreeWalker(node, NodeFilter.SHOW_ELEMENT);
  let child = walker.nextNode();
  const children = [];
  while (child) {
    const { child: childId } = buildTree(child, id);
    if (childId) children.push(childId);
    child = walker.nextNode();
  }
  result.children = children;
  return { root: id };
}

// Build the tree starting from document.body (or document.documentElement)
const root = document.body || document.documentElement;
const { root: rootId } = buildTree(root);

// Collect element references for later lookup
const refs = {};
const elems = document.querySelectorAll('[id]');
if (elems.length) {
  elems.forEach(el => {
    refs[el.id] = {
      tag: el.tagName.toLowerCase(),
      text: el.textContent?.trim().substring(0, 100) || '',
    };
  });
}

// Post the result back to the parent context
window.postMessage({ type: 'snapshot', data: { tree: [rootId], refs } }, '*');