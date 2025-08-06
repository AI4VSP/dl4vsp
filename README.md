# An extensive empirical study of the effect of pre-trained models on vulnerability severity prediction
**Research Design**  
This study employs an empirical analytical approach to systematically assess the performance of five pre-trained language models (PLMs) and five classifier models in the classification of vulnerability text severity levels. Through comparative experimentation, this research aims to elucidate the differences in classification effectiveness across various model combinations within this specialized domain.  

**Model Configuration**  
Pre-trained language models: ALBERT, BERT, RoBERTa, CodeBERT, XLNet  
Classifier models: CNN, Bi-LSTM, Bi-LSTMA, Linear, MLP  

**Experimental Parameters**  
`run_BugDescription.py --do_train --learning_rate=2e-5 --num_train_epochs=4 --train_batch_size=32 --test_batch_size=32 --print_step=10`

