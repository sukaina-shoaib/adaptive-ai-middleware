import os
import base64
import httpx

class ModelAdapters:
    async def generate(self, route, prompt):
        provider, model = route['provider'], route['model']
        async with httpx.AsyncClient(timeout=120) as client:
            if provider == 'groq':
                response = await client.post('https://api.groq.com/openai/v1/chat/completions', headers={'Authorization':'Bearer '+os.environ['GROQ_API_KEY']}, json={'model':model,'messages':[{'role':'user','content':prompt}],'temperature':0.2,'max_completion_tokens':2048})
                response.raise_for_status()
                data = response.json()
                return {'text':data['choices'][0]['message']['content'],'usage':data.get('usage',{})}
            if provider == 'gemini':
                response = await client.post(f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent',headers={'x-goog-api-key':os.environ['GEMINI_API_KEY']},json={'contents':[{'parts':[{'text':prompt}]}],'generationConfig':{'temperature':0.2,'maxOutputTokens':2048}})
                response.raise_for_status()
                data = response.json()
                return {'text':''.join(p.get('text','') for p in data['candidates'][0]['content']['parts'] if not p.get('thought')),'usage':data.get('usageMetadata',{})}
            if provider == 'cloudflare':
                account = os.environ['CLOUDFLARE_ACCOUNT_ID']
                response = await client.post(f'https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}',headers={'Authorization':'Bearer '+os.environ['CLOUDFLARE_API_TOKEN']},json={'prompt':prompt,'steps':4})
                response.raise_for_status()
                if response.headers.get('content-type','').startswith('image/'):
                    image = base64.b64encode(response.content).decode()
                else:
                    image = response.json()['result']['image']
                return {'image_base64':image,'usage':{}}
            raise ValueError('Unknown provider')
