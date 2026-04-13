import pandas as pd
import numpy as np
import os
from scipy.signal import find_peaks
from scipy import signal


def data_extract():
    try:
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        file_path=os.path.join(project_root,'files','dataset','creditcard.csv')
        df=pd.read_csv(file_path)
    except Exception as e:
        print("读取失败，因为",str(e))  
        return  
    
    #新开一个特征表用来存放计算特征，继承原表索引保证行对齐 主要不要用value会导致索引丢失对不齐
    features=pd.DataFrame(index=df.index)
    #小额金额检测 按照梯度进行划分 
    #虽然py可以1<a<5链式比较，但对于Series会失效，可以用between 默认是[ ]
    #金额是否为0
    features['is_amount_equals_0']=(df['Amount']==0).astype(int)
    #金额是否<1
    features['is_amount_<1']=(df['Amount']<1).astype(int)
    #金额是否1<=Amount<10
    features['is_amount_>=1_and_<10']=(df['Amount'].between(1,10,inclusive='left')).astype(int)
    #金额是否10<=Amount<100
    features['is_amount_>=10_and_<100']=(df['Amount'].between(10,100,inclusive='left')).astype(int)
    
    #交易时段检测
    #正常交易倾向于发生在非凌晨段，异常交易倾向于发生在凌晨
    features['is_midnight']=(((df['Time'].astype(float)/3600)%24).between(0,6,inclusive='left')).astype(int)
    #异常交易还倾向于发生在下午5-7点，而此时正好是正常交易低峰期
    features['is_nightfall']=(((df['Time'].astype(float)/3600)%24).between(5,8,inclusive='left')).astype(int)
    #由于此时异常交易和正常交易呈现相反的特征，利用Amount计算交叉特征
    features['is_nightfall_and_small_amount']=(((df['Time'].astype(float)/3600)%24).between(5,7,inclusive='left') & df['Amount'].between(1,10,inclusive='left')).astype(int)


    #交易频率检测
    #一分钟内的交易频率 
    #这里window不能直接用60，否则会变成直接60行数据，但是同一秒内可能会有好几个交易数据，
    #那么只60行数据可能无法完整提取一分钟的所以交易数据
    #时间转换
    df['time_offset_sec']=pd.to_timedelta(df['Time'],unit='s')#按照秒转换为时间长度，格式：a days xx:yy:zz
    features['transaction_frequency_1min']=df.rolling(
        window='60s',
        on='time_offset_sec'
    )['Amount'].count()   
    
    #一小时内交易频率
    df['time_offset_hour']=pd.to_timedelta(df['Time'],unit='s')
    features['transaction_frequency_1hour']=df.rolling(
        window='1h',
        on='time_offset_hour'
    )['Amount'].count()  
    
    df_copy=df.copy()
    #当前一小时内对比过去一小时内，每一分钟的交易金额的总和和波动cv(std/mean)
    #要根据原df内容中的根据时间戳进行滑动处理，所以计算出的特征先放进df_copy里，计算完在放进features
    df_copy['sum_amount_one_hour']=df_copy.rolling(
       window='1h',
       on='time_offset_sec'
    )['Amount'].sum()
    df_copy['mean_sum_amount_one_hour']=df_copy.rolling(
        window='1h',
        on='time_offset_sec')['sum_amount_one_hour'].mean()
    df_copy['std_sum_amount_one_hour']=df_copy.rolling(
        window='1h',
        on='time_offset_sec')['sum_amount_one_hour'].std()
    #除法注意fillna 可能会产生无穷大Inf，也有可能产生缺失值，都需要处理。
    df_copy['cv_sum_amount_one_hour']= df_copy['std_sum_amount_one_hour']/df_copy['mean_sum_amount_one_hour'].\
    replace([np.inf,-np.inf], 0).fillna(0)

    amount_cols=['sum_amount_one_hour','mean_sum_amount_one_hour','std_sum_amount_one_hour']
    features[amount_cols]=df_copy[amount_cols]


    #V1~V28可提供的特征
    #其中V3 V11 V15 V25都和Time负相关，特别是V3，高达-0.42
    #V1 V2 V3 V5和Amount负相关，V2和V5最显著。V6 V7 V20和Amount正相关，V7和V20最显著。
    #V3 V7 V10 V12 V14 V16 V17和Class负相关，V14和17最显著。
    #先提取最显著的V3 V2 V5 V7 V20 V14 V17
    #significant_cols=['V2','V3','V5','V7','V14','V17','V20']
    #features[significant_cols]=df[significant_cols]

    #直接把所有的都加进去！
    significant_cols=['V1','V2','V3','V4','V5','V6','V7','V8','V9','V10',
    'V11','V12','V13','V14','V15','V16','V17','V18','V19','V20',
    'V21','V22','V23','V24','V25','V26','V27','V28','Time','Amount',]
    features[significant_cols]=df[significant_cols]
    
    #将V进行组合，放大信号
    #组合所有最强相关系数
    features['V_combined1']=df['V3']*df['V2']*df['V5']*df['V7']*df['V20']*df['V14']*df['V17']*0.14
    features['V_combined2']=df['V14']*df['V17']
    features['V_combined3']=np.abs(df['V14'])-np.abs(df['V17'])
    features['V_combined3_plus']=df['V14']-df['V17']
    features['V_combined4']=df['V2']*df['V5']
    features['V_combined5']=np.abs(df['V2']-df['V5'])
    #组合其他同正负系数的V
    features['V_combined6']=df['V11']+df['V15']+df['V25']
    features['V_combined7']=df['V10']+df['V12']+df['V16']
    
    #有v14和v17的箱型图可知，正常的v14倾向于聚集在-1~1 异常的v14倾向于聚集在-4~-8 
    #所以我们以0和-8的两者中点-4作为交界进行划分
    features['V14_lower_-4']=(df['V14']<-4).astype(int)
    #正常的v17倾向于聚集在0附近 异常的v14倾向于聚集在-4附近
    #所以我们以0和-4的两者中点-2作为交界进行划分
    features['V17_lower_-2']=(df['V17']<-2).astype(int)
    
    
    #由pairplot中得到的结果提取体征，重点看图中蓝色橙色有上下左右明显交错的。这里主要抓橙色，即诈骗交易。
    #第一列Amount，可知v2 v3 v5 v7 v14 v17 v20倾向于聚集在小金额区域，再根据V的分布范围再进行划分。（比图中交界点更往下更严格一点）
    #v7
    features['V_combined8']=((df['Amount']<100)&(df['V7']<-28)).astype(int)
    #v14
    features['V_combined9']=((df['Amount']<100)&(df['V14']<-8)).astype(int)
    #v17
    features['V_combined10']=((df['Amount']<100)&(df['V17']<-5)).astype(int)
    #v14和v17
    features['V_combined11']=((df['V14']<-8)&(df['V17']<-5)).astype(int)
    #v14和v17严格版，因为原图有大量蓝橙色重叠，我们这里抓左下角几乎只有橙色点的部分
    features['V_combined12']=((df['V14']<-10)&(df['V17']<-20)).astype(int)
    #v20和v14
    features['V_combined13']=((df['V14']<-10)&(df['V20'].between(0,20))).astype(int)
    #v20和v17
    features['V_combined14']=((df['V17']<-5)&(df['V20'].between(0,20))).astype(int)
    
    #最后把我们需要预测的Class放进去
    features['Class']=df['Class']
    
    
    #图方便，后续要在训练集上填充
    features=features.fillna(0)
    
    try: 
        save_dir=os.path.join(project_root,'files','csv')
        os.makedirs(save_dir, exist_ok=True)
        save_path=os.path.join(save_dir,'features.csv')    
        features.to_csv(
            save_path,
            index=False,#索引，若不False会多出一列叫unnamed的索引列。
            encoding='utf-8-sig',
            header=True,#是否保存第一行的列名，默认就是True
        )
        print('保存成功')
    except Exception as e:
        print('保存失败，因为',str(e))
        
    
    
    
    
data_extract()