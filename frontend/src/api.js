// All calls go to our own back end. No API keys ever live in the front end.
// VITE_API_URL is the Lambda Function URL in production; empty means same origin
// (the Vite dev proxy, or the Vercel-function fallback).
export const API_BASE = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}/api${path}`, options)
  if (res.status === 204) return null
  const body = await res.json().catch(() => ({}))
  if (!res.ok) {
    const detail = Array.isArray(body.detail)
      ? body.detail.map((d) => `${d.loc?.at(-1)}: ${d.msg}`).join('; ')
      : body.detail
    throw new Error(detail || `Request failed (${res.status})`)
  }
  return body
}

const json = (method, data) => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(data),
})

async function putToS3(upload, file) {
  const res = await fetch(upload.url, { method: 'PUT', headers: upload.headers, body: file })
  if (!res.ok) throw new Error(`S3 upload failed (${res.status})`)
}

// Runs fn over items with at most `limit` in flight.
async function pool(items, limit, fn) {
  const out = []
  let next = 0
  const workers = Array.from({ length: Math.min(limit, items.length) }, async () => {
    while (next < items.length) {
      const i = next++
      out[i] = await fn(items[i], i)
    }
  })
  await Promise.all(workers)
  return out
}

export const api = {
  config: () => request('/config'),
  listJobs: () => request('/jobs'),
  getJob: (id) => request(`/jobs/${id}`),
  createJob: (data) => request('/jobs', json('POST', data)),
  updateJob: (id, data) => request(`/jobs/${id}`, json('PATCH', data)),
  shortlist: (jobId) => request(`/jobs/${jobId}/candidates`),
  addCandidate: (jobId, data) => request(`/jobs/${jobId}/candidates`, json('POST', data)),
  uploadPdf: (jobId, file) => {
    const form = new FormData()
    form.append('file', file)
    return request(`/jobs/${jobId}/candidates/pdf`, { method: 'POST', body: form })
  },
  getCandidate: (id) => request(`/candidates/${id}`),
  setCandidateStatus: (id, status) => request(`/candidates/${id}`, json('PATCH', { status })),
  deleteCandidate: (id) => request(`/candidates/${id}`, { method: 'DELETE' }),
  fitReport: (id) => request(`/candidates/${id}/fit-report`, { method: 'POST' }),
  askAgent: (jobId, question, fresh = false) => request(`/jobs/${jobId}/agent`, json('POST', { question, fresh })),
  agentHistory: (jobId) => request(`/jobs/${jobId}/agent`),
  listActions: (jobId) => request(`/jobs/${jobId}/actions`),
  editAction: (id, data) => request(`/actions/${id}`, json('PATCH', data)),
  confirmAction: (id) => request(`/actions/${id}/confirm`, { method: 'POST' }),
  discardAction: (id) => request(`/actions/${id}/discard`, { method: 'POST' }),

  // Batch PDF upload. With S3 configured: pre-signed PUTs straight to S3, then the API
  // processes the keys a few at a time. Without S3: one multipart request per file.
  async uploadBatch(jobId, files, { s3, onProgress }) {
    const result = { created: 0, errors: [] }
    // onProgress(message, done, total) drives the progress bar.
    const report = (msg, done, total) => onProgress?.(msg, done, total)
    if (!s3) {
      for (const [i, f] of files.entries()) {
        report(`Reading ${i + 1} of ${files.length}: ${f.name}`, i, files.length)
        try {
          await this.uploadPdf(jobId, f)
          result.created++
        } catch (err) {
          result.errors.push({ filename: f.name, error: err.message })
        }
      }
      return result
    }
    const signed = []
    for (let i = 0; i < files.length; i += 50) {
      const part = files.slice(i, i + 50)
      const { uploads } = await request(`/jobs/${jobId}/uploads`, json('POST', { files: part.map((f) => ({ filename: f.name })) }))
      signed.push(...uploads)
    }
    let sent = 0
    const ok = await pool(signed, 4, async (u, i) => {
      try {
        await putToS3(u, files[i])
        sent++
        report(`Uploaded ${sent} of ${files.length} to S3`, sent, files.length * 2)
        return u
      } catch (err) {
        result.errors.push({ filename: u.filename, error: err.message })
        return null
      }
    })
    const ready = ok.filter(Boolean)
    for (let i = 0; i < ready.length; i += 5) {
      report(`Extracting entities: ${Math.min(i + 5, ready.length)} of ${ready.length}`, files.length + i, files.length * 2)
      const batch = ready.slice(i, i + 5).map((u) => ({ key: u.key, filename: u.filename }))
      try {
        const out = await request(`/jobs/${jobId}/candidates/s3`, json('POST', { files: batch }))
        result.created += out.created.length
        result.errors.push(...out.errors)
      } catch (err) {
        result.errors.push(...batch.map((b) => ({ filename: b.filename, error: err.message })))
      }
    }
    return result
  },
}
