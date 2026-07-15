from flask import Flask, render_template, request, jsonify
from generation.generation import main
from src.vectorizer import Vectorizer
from src.retriever import Mainretriever
vt=Vectorizer()

db=vt.dense_vectorizer()

rt=Mainretriever()

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():
    query = request.form.get("query", "")
    print(query)
    # ---------------------------------------------------------
    # No response logic here. Put your answer manually below.
    context=rt.TopKretriever(db,query,5)
    sys_prompt=f"You are a senior advisor of Course Details give answer based on the context below. if the question be answered using the context below, if you dont know the answer give response that please visit the office.{context} this is context to answer this {query}.  "
    response = main(sys_prompt)# <-- assign your answer here
    # ---------------------------------------------------------

    return jsonify({"query": query, "response": response})


if __name__ == "__main__":
    app.run(debug=True)
