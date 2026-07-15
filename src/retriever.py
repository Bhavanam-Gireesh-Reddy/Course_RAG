class Mainretriever:
    def __init__(self):
        pass

    def TopKretriever(self, db, question, TOP_K):
        retriever = db.as_retriever(search_kwargs = {"k":TOP_K})
        retriever_doc = retriever.invoke(question)
        context = "\n\n".join([doc.page_content for doc in retriever_doc])

        return context
    
    def mmr_retriever(self, question, db, TOP_K):
        retriever = db.max_marginal_relevance_search(query = question, k = TOP_K, fetch_k = 20, lambda_mult = 0.5)
        retriever_doc = retriever.invoke(question)
        context = "\n\n".join([doc.page_content for doc in retriever_doc])

        return context