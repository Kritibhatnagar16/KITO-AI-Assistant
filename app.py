from flask import Flask, render_template, request, jsonify
import ollama

app = Flask(__name__)

MODEL_NAME = "lemma3"  # Make sure you have pulled this model

@app.route("/chat", methods=["GET", "POST"])
def chat():
    response_text = ""
    if request.method == "POST":
        user_input = request.form.get("user_input")
        # Ollama chat call
        response = ollama.chat(model=MODEL_NAME, messages=[{"role": "user", "content": user_input}])
        response_text = response["message"]
        return jsonify({"response": response_text})
    return render_template("chat.html")

if __name__ == "__main__":
    app.run(debug=True)


##cd "C:\Users\bhatn\Desktop\data science upflairs\Data-Science-AI-and-ML\Portfolio of kriti\ai_demos\chatgpt_clone"
##cd ai_demos/chatgpt_clone


    
