import pandas as pd
import numpy as np
import os
import seaborn as sb
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict,cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import make_scorer,precision_score,recall_score,f1_score,accuracy_score
from sklearn.model_selection import cross_validate
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay
from sklearn.metrics import classification_report
from sklearn.metrics import precision_recall_curve
import joblib
from scipy.stats import randint, uniform
from sklearn.feature_selection import RFECV
from sklearn.model_selection import KFold
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier
import optuna
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve
from sklearn.metrics import classification_report

IS_OPTUNA_STUDY=True


#超参数调优 
#optuna的trial是独立的，每次都要完整训练+评估模型。
def optuna_study(X,y):# 这里应该独立再次划分而不是直接使用划分后的x/y_train/test，会导致过拟合
    X_train,X_test,y_train,y_test=train_test_split(
        X,y,
        stratify=y,
        train_size=0.8,
        test_size=0.2
    )
    def objective(trial):
        study_params={
        'n_estimators': trial.suggest_int('n_estimators', 500, 3000),
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.08, log=True),
        'max_depth': trial.suggest_int('max_depth', 3, 9),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 12),
        'gamma': trial.suggest_float('gamma', 0.0, 4.0),
        'subsample': trial.suggest_float('subsample', 0.65, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 5.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 10.0, log=True),   
        
            }
        model=ImbPipeline([
        ('st',StandardScaler()),
        ('sm',SMOTE(random_state=42,k_neighbors=3)),#注意，SMOTE完全不支持NaN 也要注意训练集  放此处会有数据泄露问题，以后修改
        ('xgb',XGBClassifier(
            n_estimators=1000,          
            #early_stopping_rounds=50,#让训练自动停在最佳轮数 在Pipe里无法生效
            learning_rate=0.03,  #0.01~0.3 学习率，越小越稳越泛化，但需要更多树。 越多收敛快，越容易过拟合。 调到0.03数量级树的数量要放大5~10倍      
            max_depth=6,         # 层数低训练快。太深了容易过拟合    
            min_child_weight=1,  #1~10 越大越保守，防止过拟合 越小分裂越细，更灵活
            gamma=0,             #0~5 越大越保守
            subsample=1.0,       #0.5~1 每棵树抽样多少比例样本 越大越稳定，但容易过拟合 越小越随机
            colsample_bytree=1.0,
            reg_alpha=0,
            reg_lambda=1,
            random_state=42,
            objective='binary:logistic',
            tree_method='hist',       
            device='cuda',           
            eval_metric='logloss',    
        ))
        ])
        
        
        #训练前，x_train需要填充NaN。(注意，只在训练集上填充)
        model.fit(X_train,y_train)
        #评估
        #用验证集评估 AUC
        preds_proba=model.predict_proba(X_test)[:, 1]
        auc=roc_auc_score(y_test,preds_proba)
        return auc  # 必须return分数作为评估指标
        
    #study=optuna.create_study(direction='maximize') 默认是最小化处理loss之类的，对于auc要最大化单独规定
    study=optuna.create_study(
        direction='maximize',
        pruner=optuna.pruners.MedianPruner(
        n_startup_trials=5,  #前5次试验不剪枝先收集点数据
        n_warmup_steps=10,   #前10轮迭代不剪枝
        interval_steps=10    #每隔10轮检查一次是否需要掐断
        )
                              )#对AUC要最大化
    study.optimize(
        objective,
        n_trials=20,

        
        )
    print('最佳参数为')
    for i,j in study.best_params.items():
        print(f'{i}:{j}')
    return study.best_params   
    
        
        



#这里使用xgboost训练，更适合处理稀疏特征。
def training():
    try:
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        file_path=os.path.join(project_root,'files','csv','features.csv')
        df=pd.read_csv(file_path)
    except Exception as e:
        print("读取失败，因为",str(e))  
        return  

    X=df.drop(columns=['Class'])
    y=df['Class']

    #划分数据集
    X_train,X_test,y_train,y_test=train_test_split(
        X,y,
        stratify=y,
        train_size=0.8,
        test_size=0.2
    )

    #超参数调优 
    if IS_OPTUNA_STUDY is True:
        study_params=optuna_study(X,y)
         #管线
        model=ImbPipeline([
        ('st',StandardScaler()),
        #('rus',RandomUnderSampler(random_state=42,sampling_strategy=0.1)),#欠采样会丢掉大量有效数据，不建议。sampling_strategy=0.5代表少数类:多数类的比例 原本几乎是1：99,现在变成1:10
        #('sm',SMOTE(random_state=42,k_neighbors=3,sampling_strategy=0.5)),#注意，SMOTE完全不支持NaN 现在少数类：多数类是0.5
        ('sm',SMOTE(random_state=42,k_neighbors=3)),
        ('xgb',XGBClassifier(
           **study_params,
           scale_pos_weight=10,#负样本/正样本比例，重要参数，相当于告诉欺诈样本比正常样本重要10倍
        ))
        ])
    else:
        model=ImbPipeline([
        ('st',StandardScaler()),
        ('sm',SMOTE(random_state=42,k_neighbors=3)),
        ('xgb',XGBClassifier(   
            n_estimators=2062,
            learning_rate=0.02351421927316511,
            max_depth=5,
            min_child_weight=3,
            gamma=1.1880618657354778,
            subsample=0.8808819558828211,
            colsample_bytree=0.9764238698801497,
            reg_alpha=1.0933173956235351e-08,
            reg_lambda=0.1076906065366014,
            scale_pos_weight=10,#负样本/正样本比例，重要参数，相当于告诉欺诈样本比正常样本重要10倍
        ))
        ])
    
  
    
    #交叉验证 样本差距过大，用分层
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    cv_scores=cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring={
            'auc':'roc_auc',
            'f1':'f1',
            'accuracy':'accuracy',
            'precision':'precision',
            'recall':'recall'
        },
        n_jobs=-1
    )
    print('5折交叉验证结果是')
    #items是个类似('test_score', [0.8, 0.85, 0.82])的元祖，通过索引访问。其中key有个组，value有多个值。
    # for items in cv_scores.items():
    #可以用key和value来获取，就不用索引访问items.
    for key,value in cv_scores.items():
        print(f'{key}:{value}')
        print(f'{key}的平均值:{np.mean(value):.2f}+-{np.std(value):.2f}')
    
    
    #交叉验证完毕，训练
    model.fit(X_train,y_train)
    
    #用测试集去预测
    y_pred=model.predict(X_test)#预测的类别
    #y_score两列矩阵，一列正常，一列诈骗，每行的数据都是每个样本正常/诈骗的概率。这里取出所有样本诈骗概率列
    y_score_test=model.predict_proba(X_test)[:,1] #预测的概率。测试集的。用于后续找最佳阈值。model自带方法，让已经训练好的模型对数据进行预测
    y_score_cv=cross_val_predict(model,X,y,cv=cv,method='predict_proba')[:,1]#全量样本的。注意，这是sklearn的方法，在交叉验证过程中，让模型对没见过的数据进行预测，完全没见过自己，避免过拟合
    #再注意，此处要用全量X y

    
    #混淆矩阵
    cm=confusion_matrix(y_test,y_pred)#不要在此处label，除非将0和1进行映射
    ConfusionMatrixDisplay(cm,display_labels=['normal','cheat']).plot()#在此处label
    plt.title('Confusion Matrix of Normal and Cheat Transactions')
    graphs_path=os.path.join(project_root,'files','02training_graph')
    os.makedirs(graphs_path, exist_ok=True)
    plt.savefig(os.path.join(graphs_path,'00cm.png'))
    plt.close()
    
    #roc:看模型把正类排在前面的能力,所以在之前的y_scores_test需要取第二列而不是第一列数据。
    #当项目平衡时，适合用来选阈值。而此项目极度不平衡，导致选出阈值极低，导致precision极小。所以此项目采用pr曲线选阈值更合理。
    #横轴：FPR（假阳性率/误报率）
    #纵轴：TPR（True Positive Rate，真阳性率/召回率/Recall）
    #TPR=TP/(TP+FN)
    
    #全局评估auc
    auc=roc_auc_score(y,y_score_cv)
    print('AUC：',auc)
    fpr,tpr,thresholds_test=roc_curve(y,y_score_cv)
    auc_cv=roc_auc_score(y,y_score_cv)
    plt.plot(fpr,tpr)
    plt.plot([0,1],[0,1])#再画一条对角线
    plt.xlim([0.0,1.0])#x轴显示范围
    plt.xticks(np.arange(0,1.2,0.2))
    plt.ylim([0.0,1.0])
    plt.yticks(np.arange(0,1.2,0.2))
    plt.title('AUC')
    plt.savefig(os.path.join(graphs_path,'01auc.png'))
    plt.close()
    
    #全局评估pr
    
    # ---------此处代码已废弃，AUC不适合用于找阈值 ---------
    # #用得到的阈值筛选y_score得到最佳结果
    # #不可y_pred_best=(y_score>=thresholds).astype(int)，y_score和备选阈值thresholds的数量对不上。
    # #寻找约登指数：tpr-fpr，指数越大，模型分类能力越大
    # #此处根据真实的金融场景进行加权：抓住坏人是冤枉的8倍重要，防止precision过低
    # weighted_tpr_index=8
    # best_y_score_idx=np.argmax(weighted_tpr_index*tpr_test-fpr_test)
    # best_threshold=thresholds_test[best_y_score_idx]
    # y_pred_best=(y_score_test>=best_threshold).astype(int) #此处是一堆值比较一个标量
    # print(classification_report(y_test,y_pred_best))#基于测试集的报告而不是全量样本，考验真实泛化能力。
    
    #pr曲线 当样本不平衡时，可以用于选阈值。所以我们pr来选
    #和auc找阈值不同(找最大差的tpr和fpr位置)，这里是通过找最佳f1 score的位置来找最佳threshold
    
    
       
    
    #shap特征重要性

    
    #保存模型
    

training()    