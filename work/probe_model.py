import json, struct, urllib.request, pathlib

url = 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main/model.safetensors'
def fetch(start, end):
    req = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}', 'User-Agent': 'weight-compression-experiment/1.0'})
    with urllib.request.urlopen(req, timeout=30) as response:
        if response.status != 206:
            raise RuntimeError(f'Range not supported: {response.status}; declining full download')
        data = response.read(end-start+2)
        if len(data) != end-start+1:
            raise RuntimeError(f'Unexpected response size: {len(data)} expected {end-start+1}')
        return data

if __name__ == '__main__':
    header_len = struct.unpack('<Q', fetch(0, 7))[0]
    if header_len > 10_000_000:
        raise RuntimeError('Invalid safetensors header')
    header = json.loads(fetch(8, 7+header_len))
    path = pathlib.Path(__file__).parent/'qwen_header.json'
    path.write_text(json.dumps({'url':url, 'data_start':8+header_len, 'tensors':header}, indent=2))
    chosen = {k:v for k,v in header.items() if ('layers.0.' in k or 'layers.12.' in k or 'layers.23.' in k) and k.endswith('weight')}
    print(json.dumps(chosen, indent=2))
