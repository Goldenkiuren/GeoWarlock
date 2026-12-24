// Talking to the local server, and turning dropped or picked files into a list.

export async function postJSON(path, body) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  let data = {};
  try { data = await response.json(); } catch { /* not JSON: use the status below */ }
  if (!response.ok) {
    throw Object.assign(new Error(data.error || `server answered ${response.status}`), { code: data.code });
  }
  return data;
}

export function readAsDataURL(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

const IMAGE_NAME = /\.(jpe?g|png|webp)$/i;
export const isImage = (file) => file.type.startsWith("image/") || IMAGE_NAME.test(file.name);

// Files from an <input type=file> (with webkitdirectory, they carry their folder path).
export function filesFromInput(input) {
  return [...input.files].map((file) => ({ file, path: file.webkitRelativePath || file.name }));
}

// Files from a drop, walking into dropped folders: [{file, path: "folder/sub/name.jpg"}].
export async function filesFromDrop(dataTransfer) {
  const entries = [...dataTransfer.items]
    .map((item) => item.webkitGetAsEntry?.())
    .filter(Boolean);
  if (!entries.length) return [...dataTransfer.files].map((file) => ({ file, path: file.name }));
  const found = [];
  const walk = async (entry, prefix) => {
    if (entry.isFile) {
      const file = await new Promise((resolve, reject) => entry.file(resolve, reject));
      found.push({ file, path: prefix + file.name });
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      // readEntries returns at most ~100 entries per call, so read until it's empty.
      for (;;) {
        const batch = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
        if (!batch.length) break;
        for (const child of batch) await walk(child, `${prefix}${entry.name}/`);
      }
    }
  };
  for (const entry of entries) await walk(entry, "");
  return found;
}

// Hidden files and system clutter (".DS_Store", "Thumbs.db") aren't photos.
export const visible = ({ path }) => !path.split("/").some((part) => part.startsWith(".")) && !/thumbs\.db$/i.test(path);
