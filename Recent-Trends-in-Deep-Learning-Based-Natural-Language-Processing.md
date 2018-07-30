# Important Points
* Review significant deep learning related models and methods employed for various NLP tasks and provide overview of their evolution
* Authors discuss
* * Concept of distributed representation such as Word Embeddings
* * Convolutional NNs and their applications in NLP 
* * Recurrent NNS and their applications
* * Recursive NNs and their applications 
* * Recent applications of reinforcement learning 
* * Summarizes the performance of a series of deep learning methods on standard datasets for NLP tasks

## Distributed Representation
* Words with similar meanings tend to occur in similar context, i.e, vectors capture the characteristics of the neighbors of a word
* Often used as the first data processing layer in a deep learning model
* Advantage of this representation is that it capture similarity between words
* Captures valuable information even in smaller dimensionality
* Different methods of constructing word embeddings:
* * Continuous bag-of-words(CBOW)
* * Skip-gram models
* * Count-based model (frequency based)

### Word2vec
* Two models; CBOW and skip-gram models were proposed
* * **CBOW** computes the conditional probability of a target word given the context words surrounding it across a window of size k 
* * **Skip-gram** predicts the surrounding context words given the central target word
* Context words are assumed to be located symmetrically to the target words within a distance equal to the window size in both directions. 
* Word embedding dimension is determined by the accuracy of prediction, as the embedding dimension increases, accuracy of prediction also increases until it converges at some point, which is considered the optimal embedding dimension as it it is the shorted without compromising accuracy
* Normally, it is 300 or 400 dimension, as it works in most of the cases
#### Limitations
* One limitation of individual word embeddings is their **inability to represent phrases**, where the combination of two or more words such as idioms like "hot potato" or named entities such as "Boston Globe" does not represent the combination of meanings of individual words. 
* **Solution proposed by Mikolov et al.**, is to identify such phrases based on word co-occurrence and train embeddings for them separately. 
 
### Character Embeddings
* It is useful for languages where text is not composed of separated words but individual characters and the semantic meaning of words map to its compositional characters(such as Chinese)

## Convolutional Neural Networks(CNNs)
*  Since we are able to represent words in the form of vectors, therefore, there is need for an effective feature function that extracts higher-level features from constituting words or n-grams
* These abstract/useful/informative features are used for NLP tasks such as sentiment analysis, summarization, machine translation, and question answering(QA).
* CNNs have the ability to extract salient n-gram features from the input sentence to create an informative latent semantic representation of the sentence for downstream tasks.

![CNN_text](https://github.com/rameshjesswani/NLP-/blob/master/images/CNN_text.png)

* First a given sentence is converted into vectors using word2vec, now we have to matrix of words in sentence
* Then we apply convolution layer that consist of filters/kernals, to extract the features from the words.
* Each convolution layer consist of non-linear activation function such as ReLU or tangent.
* After that pooling layer is applied to reduce the dimensionality and computation, and keeps only valuable information.
* Lastly, fully connected layer is applied with activation function as softmax. 
* **Two main Paradigms**:
* * **Context Window Modeling**:

![Window_approach](https://github.com/rameshjesswani/NLP-/blob/master/images/window_approach.png)
* * * Image taken from [Natural Language Processing(Almost) from Scrath](http://www.jmlr.org/papers/volume12/collobert11a/collobert11a.pdf)
* * *   However,  many  NLP  tasks,  such  as  NER, POS  tagging,  and  SRL,  require  word-based  predictions.  To adapt CNNs for such tasks, a window approach is used, which assumes  that  the  tag  of  a  word  primarily  depends  on  its neighboring words
* * * For each word, thus, a fixed-size window surrounding  itself  is  assumed  and  the  sub-sentence  ranging within the window is considered.
* * * This can be used for tagging or finding part of speech of words. Idea is to get the surrounding context before tagging. 
* * * As is above figure, we want to determine details(POS tag) of word "on" in the sentence "cat sat on the mat", first we get information of surrounding words and then using Lookup table(you give embedding vector for each word from trained model) and then apply activation function.
  
* * **Sentence Modeling**:
* * * Do convolution to extract n-grams, pooling to combine over whole sentence
* * * Again, for each word, we convert each word into the vector. This vector we get from the word embedding trained model. **Vectors for each word are concatenated(not added)** 
* * * A  number  of  convolutional  filters,  also  called kernels (typically hundreds), of different widths slide over the entire word embedding matrix
* * * A convolution layer is usually followed by a  max-pooling  strategy,  which  subsamples  the input typically by applying a max operation on each filter.
* * * Word  embeddings  can  be  initialized  randomly  or  pre-trained  on  a  large  unlabeled  corpora
* * *  This combination of convolution layer followed by max pooling is often stacked to create deep CNN networks.
* * * These sequential convolutions  help  in  improved  mining  of  the  sentence  to grasp a truly abstract representations comprising rich semantic information
![sentence_approach](https://github.com/rameshjesswani/NLP-/blob/master/images/sent_approach_nw.png)

### Applications of CNN in NLP

* CNNs have been used for a variety of sentence classification tasks, including sentiment, question type classification, showing competitive results. 
* CNNs  have  also  been  extensively  used  in  other  tasks.  For example,  Denil  et  al.  [54]  applied  DCNN  to  map  meanings of  words  that  constitute  a  sentence  to  that  of  documents  for summarization
* CNNs  are  wired  in  a  way  to  capture  the  most  important information  in  a  sentence.  Traditional  max-pooling  strategies perform  this  in  a  translation  invariant  form.  However,  this often  misses  valuable  information  present  in  multiple  facts within the sentence.
* To overcome this loss of information for multiple-event modeling, Chen at al. proposed a modified pooling strategy called **dynamic multi-pooling CNN(DMCNN)

### Summary 

* Overall, CNNs are extremely effective in mining semantic clues in contextual windows. However, they are very data heavy models.   They  include  a  large  number  of  trainable parameters  which  require  huge  training  data.  This  poses  a problem   when   scarcity   of   data   arises.
* Another persistent issue with CNNs is their inability to model long-distance contextual information and preserving sequential order in their representation. 
* Other networks like recursive models reveal themselves as better suited for such
learning.

## Recurrent Neural Networks

* RNNs have “memory” over previous computations and use this information in current processing.
* These N/Ws are useful for many  NLP  tasks  such  as  language modeling, machine translation, speech recognition, image captioning.
* RNN performs sequential processing by modeling units(such as characters, words or even sentences) in sequence, and has ability to capture the inherent sequential nature present in language.
* RNNs also have ability to model variable length of text, including very long sentences, paragraphs and even docs.

### **CNNs vs RNNs**

* Yin  et  al.(Comparative study of cnn and rnn for natural language processing)  provided  interesting  insights  on  the  comparative performance between RNNs and CNNs. 
* After testing on  multiple  NLP  tasks  that  included  sentiment  classification, QA,  and  POS  tagging,  they  concluded  that  there  is  **no  clear winner**:  the  performance  of  each  network  depends  on  the global semantics required by the task itself.

### Simple RNN 

![Simple RNN Network](https://github.com/rameshjesswani/NLP-/blob/master/images/Simple_RNN.png)

* Hidden state of the RNN is typically considered as network's memory element that accumulates information from other time steps. 

#### Issues with simple RNN
* RNN networks suffer from the infamous vanishing gradient problem, that makes it really hard to learn and tune the parameters of the earlier layers in the network
* These limitations was overcome by various networks such as long short-term memory(LSTM), gated recurrent units(GRUs), and residual networks(ResNets), where the first two are the most used RNN variants in NLP applications. 

### Long Short-Term Memory(LSTM)
* There is slight difference between architecture of LSTM and simple RNN, that enables it to overcome both the vanishing and exploding gradient problem.
* It has additional "forget" gates over the simple RNN.
* LSTM allows the error to backpropagate through unlimited number of time steps.
* It consists of three gates: 
* * Input gate
* * Forget gate
* * Output gate
* Hidden state is computed by taking a combination of above three gates.

### Gated Recurrent Units(GRU):
*  This network has lesser complexity and exhibits **empirically similar performances** to LSTM in most tasks. 
* Comprises of two gates; **reset and update gate**, and handles the flow of information like an LSTM memory unit
* Being less complex, GRU can be a more efficient RNN than LSTM. 
* However, researchers evaluation demonstrated the **superiority of the gated units(LSTM and GRU) over the traditional simple RNN**. But, there is no clear evaluation out of which two gating units(LSTM and GRU) is better

### Applications
* **RNN for word-level classification**: Many RNNs(bidirectional LSTM) have been used for word-level classification; to determine named entity recognition for each word present in the sentence
* **RNN for sentence-level classification**
* * Encoding entire tweets with LSTM, whose hidden state is used for predicting sentiment polarity(where sentiment is positive, negative or neutral)
* * Similar to CNN, hidden state of an RNN can also be used for semantic matching between texs
* **RNN for generating language**: Conditioned on textual or visual data, deep LSTMs have been shown to generate reasonable task-specific text in tasks such as machine translation, image captioning, etc. In such cases, the RNN is termed a decoder
* **Language Modeling**: The objective of language modeling is to capture the statistical relationship among words in a corpus, by learning to predict the next word, given a word. Based on which we will generate text one word at a time.


### Attention Mechanism



#### Motivation(What is need of attention mechanism?)

* One **potential problem** that the traditional encoder-decoder(encoder where you learn the info. and decoder where you predict the info.) framework faces is that the encoder at times is forced to encode information which might not be fully relevant to the task at hand. The **problem arises** also if the **input is long or very information-rich** and **selective encoding** is not possible.
* For example, the task of text summarization can be cast as a sequence-to-sequence learning problem, where the input is the original text and the output is the condensed version. Intuitively, it is unrealistic to expect a fixed-size vector to encode all information in a piece of text whose length can potentially be very long
* Before Attention mechanism, translation relies on reading a complete sentence and compress all information into a fixed-length vector, as you can imagine, a **sentence with hundreds of words** represented by several words will surely lead to **information loss**, **inadequate translation**, etc.
* However, **attention partially fixes this problem**. It allows machine translator to look over all the information the original sentence holds, then generate the proper word according to current word it works on and the context. It can even allow translator to zoom in or out (focus on local or global features).

 ![Encoder Decoder Architecture](https://github.com/rameshjesswani/NLP-/blob/master/images/encoder_decoder_Arch.png)

 Source (https://medium.com/@Synced/a-brief-overview-of-attention-mechanism-13c578ba9129)
#### What is Attention?
* Attention is simply a vector, often the outputs of dense layer using softmax function.

#### Architecture 

![Attention Mechanism](https://github.com/rameshjesswani/NLP-/blob/master/images/attention_arch.png)

source (https://medium.com/@Synced/a-brief-overview-of-attention-mechanism-13c578ba9129)

* This mechanism attempts to ease the above problems by allowing the decoder to refer back to the input sequence
* Specifically during decoding, in addition to the last hidden state and generated token, the decoder is also conditioned on a “context” vector calculated based on the input hidden state sequence.

* **State of the art**: 
* * Bahdanau et al. first applied the attention mechanism to **machine translation**, which improved the performance especially for long sequences
* * A similar approach was applied to the task of **summarization** by Rush et al. where each output word in the summary was conditioned on the input sentence through an attention mechanism.
* * In **image captioning**, Xu et al. conditioned the LSTM decoder on different parts of the input image during each decoding step. Attention signal was determined by the previous hidden state and CNN features.

## Recursive Network
(to be continued)