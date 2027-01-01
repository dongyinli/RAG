from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from file_history_store import get_history
from vector_stores import VectorStoreService
from langchain_community.embeddings import DashScopeEmbeddings
import config_data as config
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_models.tongyi import ChatTongyi


class RagService(object):
    def __init__(self):

        self.vector_service = VectorStoreService(
            embedding=DashScopeEmbeddings(model=config.embedding_model_name)
        )

        self.prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", "只根据我提供的参考资料和对话历史，"
                 "简洁和专业的回答用户问题。如果其中没有答案，"
                 "请直接说不知道，不要编造。参考资料:{context}。"),
                ("system", "并且我提供用户的对话历史记录，如下："),
                MessagesPlaceholder("history"),
                ("user", "请回答用户提问：{input}")
            ]
        )

        self.chat_model = ChatTongyi(model=config.chat_model_name)

        self.chain = self.__get_chain()

    def __get_chain(self):
        """获取最终的执行链"""

        retriever = self.vector_service.get_retriever()

        def format_document(docs: list[Document]):
            if not docs:
                return "无相关参考资料"

            formatted_str = ""
            for doc in docs:
                formatted_str += f"文档片段：{doc.page_content}\n文档元数据：{doc.metadata}\n\n"

            return formatted_str

        answer_chain = (
            RunnablePassthrough.assign(context=lambda value: format_document(value["docs"]))
            | self.prompt_template
            | self.chat_model
            | StrOutputParser()
        )

        # Returns {"docs": [...], "answer": "..."}, so the page can show where an answer came from
        chain = (
            RunnablePassthrough.assign(docs=RunnableLambda(lambda value: value["input"]) | retriever)
            .assign(answer=answer_chain)
            .pick(["docs", "answer"])
        )

        conversation_chain = RunnableWithMessageHistory(
            chain,
            get_history,
            input_messages_key="input",
            history_messages_key="history",
            output_messages_key="answer",
        )

        return conversation_chain


if __name__ == '__main__':
    session_config ={
        "configurable":{
            "session_id":"demo",
        }
    }
    res = RagService().chain.invoke({"input":"我之前问了什么"},session_config)
    print(res["answer"])

