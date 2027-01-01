
md5_path = "./md5.text"

# Chroma
collection_name="rag"
persist_directory="./chroma_db"

# spliter
chunk_size= 1000
chunk_overlap= 100
separators =["\n\n","\n",".","!","?","。","！","？"," ",""]

max_spliter_char_number= 1000

# Number of chunks retrieved for each question
top_k = 3

embedding_model_name="text-embedding-v4"
chat_model_name="qwen3-max"
