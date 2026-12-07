from collections import Counter
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from io import BytesIO

def word_frequency(documents, top_n=25):
    counter = Counter()
    for doc in documents:
        counter.update(str(doc).split())
    return pd.DataFrame(counter.most_common(top_n), columns=["word","count"])

def make_wordcloud_image(documents):
    text = " ".join(str(d) for d in documents)
    wc = WordCloud(width=1400, height=650, background_color="white", collocations=False).generate(text or "no text")
    fig, ax = plt.subplots(figsize=(14,6))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf

def topic_model(documents, n_topics=5):
    vec = CountVectorizer(max_features=5000, stop_words="english", min_df=2)
    X = vec.fit_transform(documents)
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, learning_method="batch", max_iter=10)
    lda.fit(X)
    terms = vec.get_feature_names_out()
    topics = []
    for component in lda.components_:
        top = component.argsort()[-10:][::-1]
        topics.append([terms[i] for i in top])
    return topics
