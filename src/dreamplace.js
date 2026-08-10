const API = '/api/dreamplace/jobs';

async function json(response) {
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || `DreamPlace API ${response.status}`);
  return body;
}

export async function getDreamPlaceStatus() {
  return json(await fetch('/api/dreamplace/status'));
}

export async function startDreamPlace(design, options = {}, onProgress = () => {}) {
  const job = await json(await fetch(API, {
    method: 'POST', headers: {'content-type': 'application/json'},
    body: JSON.stringify({design, options}),
  }));
  return waitForDreamPlace(job.id, onProgress);
}

export async function waitForDreamPlace(id, onProgress = () => {}) {
  for (;;) {
    const job = await json(await fetch(`${API}/${encodeURIComponent(id)}`));
    onProgress(job);
    if (job.status === 'completed') return job.result;
    if (job.status === 'failed' || job.status === 'cancelled') {
      throw new Error(job.error || `DreamPlace 任务${job.status}`);
    }
    await new Promise(resolve => setTimeout(resolve, 650));
  }
}
