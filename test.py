import google.generativeai as genai

genai.configure(api_key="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")
model = genai.GenerativeModel("gemini-1.5-flash")
response = model.generate_content("Hello Gemini!")
print(response.text)
