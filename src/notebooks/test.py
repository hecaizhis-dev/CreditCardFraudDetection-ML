# here is your answer
import numpy as np
from pyspark.sql.functions import udf
from pyspark.sql.types import FloatType

#load data
df=spark.read.text('story.txt').toDF('text')

#pipeline
ass= DocumentAssembler()\
    .setInputCol('text')\
    .setOutputCol('document')

sen= SentenceDetector()\
    .setInputCols(['document'])\
    .setOutputCol('sentences')\
    .setExplodeSentences(True)

tok= Tokenizer()\
    .setInputCols(['sentences'])\
    .setOutputCol('token')

nor= Normalizer()\
    .setInputCols(['token'])\
    .setOutputCol('normalized')\
    .setLowercase(True)

word2vec=Word2VecModel.pretrained('word2vec_gigaword_300', 'en')\
    .setInputCols(['normalized'])\
    .setOutputCol('embeddings')

pipeline=Pipeline(stages=[ass,
             sen,
             tok,
             nor,
             word2vec])
model=pipeline.fit(df)

result=model.transform(df)
words=result.select(explode('embeddings').alias('embedding'))\
            .select(col('embedding.result').alias('word'), 
            col('embedding.embeddings').alias('vector'))

antonyms=[
    ('benevolent','self-centered'),
    ('gentle','brutal'),
    ('kind','harsh'),
    ('warm','cold'),
    ('love','indifference')
]

word_dict={row.word: row.vector for row in words.collect()}

#cosine similarity of antonyms calculation
def calculate_cosine_similarity(w1,w2):
    vec1=np.array(w1)
    vec2=np.array(w2)
    dot=np.dot(vec1,vec2)
    norm1=np.linalg.norm(vec1)
    norm2=np.linalg.norm(vec2) 
    if norm1==0 or norm2==0:  #very important, add this code to prevent 'score isnan' 
        return 0
    return float(dot/(norm1*norm2))
    
    
for w1,w2 in antonyms:
    if w1 in word_dict and w2 in word_dict:
        print(f'cosine similarity of {w1}and {w2} is：{calculate_cosine_similarity(word_dict[w1],word_dict[w2]):.5f}')

#top ten similar words to 'kind'    
kind_vec=word_dict['kind']
similar_words=[
    (word,calculate_cosine_similarity(kind_vec,vec))
    for word,vec in word_dict.items()
    if word != 'kind'
    ]
top10=sorted(similar_words,key=lambda x: x[1],reverse=True)[:10]
for word,score in top10:  
    print(f'{word:15} score is{score:.4f}')
