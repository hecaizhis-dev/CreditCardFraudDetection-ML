import pandas as pd
import numpy as np
import os
import seaborn as sb
import matplotlib.pyplot as plt

#解决图中负号乱码
plt.rcParams['axes.unicode_minus']=False


def dataset_eda():
    try:
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        file_path=os.path.join(project_root,'files','dataset','creditcard.csv')
        df=pd.read_csv(file_path)
    except Exception as e:
        print("读取失败，因为",str(e))  
        return  

    #1.基本信息检查 
    #形状 信息 描述 缺失值数量 nan数量 重复值数量 
    print('shape is',df.shape)
    print('info is',df.info())
    print('description is',df.describe())
    print('sum of null is',df.isnull().sum())
    print('sum of NAN is',df.isna().sum())
    print('sum of duplicated is',df.duplicated().sum())
    
    #2.目标变量分布 Class
    sb.set_style('white')
    # fig,axes=plt.subplots(3,3,figsize=(10,10))
    
    
    #主seaborn，副matplot画图
    #用sb来画图 对于class,要分类计数，所以用countplot/pie也可以 但是seaborn没有饼图，seaborn说展示不如条形图准确。
    #sb.countplot(data=df,x='Class',ax=axes[0,0],stat='proportion',formatter='.3f')#
    
    graphs_path=os.path.join(project_root,'files','01eda_graph')
    os.makedirs(graphs_path, exist_ok=True)

    plt.figure(figsize=(10,6))
    plt.pie(
        x=df['Class'].value_counts().values,
        labels=['normal','Fruadulent'],
        autopct='%.4f%%',
        explode=[0,0.1],#向外偏移，第一类数据正常贴在中心，第二类数据向外偏移百分之10%，形成数目醒目对比
        
    )
    plt.title('distribution of normal and Fruadulent')
    plt.savefig(os.path.join(graphs_path,'00pie.png'))
    plt.close()
    
   
   
   #3.可解释特征分布 Time和Amount
   #对Amount：整体amount(hist图)
   #分组amount:box图，最大看出差异；小提琴图，也能看出差异，丰富信息密度；KDE图（像平滑版的hist图，展示连续变量分布情况）
    
    #3.1整体hist图 x轴为交易金额，y轴为该金额的交易次数（个数）
    #Amount取对数，否则大部分数据聚集在左侧，无法看出区别。
    sb.histplot(
        x=np.log2(df['Amount'].astype(float)+1e-5),  #注意数学处理，数据要大于0，而交易金额可能等于0。
        bins=100,
    )
    
    plt.xlabel('log2(Amount+1e-5)')
    plt.ylabel('Transaction Frequency')
    plt.title('Overall Distribution of All Transactions')
    plt.savefig(os.path.join(graphs_path,'01hi.png'))
    plt.close()
    
    #3.2 分组箱型图
    #存在过大金额和过小金额，先取对数，再进行标准化转换。
    df_copy=df.copy()
    df_copy['Amount']=np.log2(df_copy['Amount'].astype(float)+1e-5)
    df_copy['Amount']=(df_copy['Amount'].astype(float)-np.mean(df_copy['Amount'].astype(float)))/np.std(df_copy['Amount'].astype(float))
    sb.boxplot(
        x=df['Class'],
        y=df_copy['Amount'],
    )
    plt.xlabel('Class')
    plt.ylabel('log2(Amount+1e-5)_standardized')
    plt.title('Distribution of normal and Fruadulent Transactions')
    plt.savefig(os.path.join(graphs_path,'02box.png'))
    plt.close()
    
    #3.3 分组amount的kde图
    sb.kdeplot(
        data=df.assign(Class=df['Class'].map({
            0:'normal',
            1:'Fruad'
            })),#要让label上的0和1显示为normal和Fruadulent，需要使用assign进行临时替换。
        x=np.log2(df['Amount'].astype(float)+1e-5),
        hue='Class',#按照类型区分涂色
        common_norm=False#由于两类型样本差太大，所以让两者分别计算自己密度
    
    )
    plt.xlabel('log2(Amount+1e-5)')
    plt.title('KDE of normal and Fruadulent Amount')
    plt.savefig(os.path.join(graphs_path,'03kde.png'))
    plt.close()
    
    #3.4 分组小提琴图
    vp=sb.violinplot(
        data=df.assign(Class=df['Class'].map({
            0:'normal',
            1:'Fruad'
            })),
        x=np.log2(df['Amount'].astype(float)+1e-5),
        y=df['Class'].astype(str),#注意，要转换为str保证他是分类变量，否则可能被认为是0 1的连续数据画出奇怪图形。
        hue='Class',
        common_norm=False
    )
    plt.xlabel('log2(Amount+1e-5)')
    plt.ylabel('Class')
    plt.title('Violinplot of normal and Fruadulent Amount')
    handles,_=vp.get_legend_handles_labels()#注意，重新获取handles,否则生成的标签会很奇怪
    plt.savefig(os.path.join(graphs_path,'04violin.png'))
    plt.close()
    
    
    
    #对Time 画一个整体直方图和分组KDE图来分析趋势
    #3.5 整体直方图
    sb.histplot(
        data=df,
        x=(df['Time'].astype(float)/3600)%24,#把秒数转换为小时，更加直观
        bins=100
    )
    plt.title('Overall Transaction Time Distribution')
    plt.xticks(np.arange(0,25,1))#设置X坐标轴显示步长 [0,25]
    plt.savefig(os.path.join(graphs_path,'05timehist.png'))
    plt.close()
    
    #3.6 分组kde图
    sb.kdeplot(
        data=df.assign(Class=df['Class'].map({
            0:'normal',
            1:'Fruad'
            })),
        x=(df['Time'].astype(float)/3600)%24,#把秒数转换为小时，更加直观
        hue='Class',
        common_norm=False
    )
    plt.title('KDE of Normal and Fruadulent Transactions')
    plt.xticks(np.arange(0,25,1))
    plt.savefig(os.path.join(graphs_path,'06timekde.png'))
    plt.close()
    
    
    #挖掘v1~v28的关系
    #3.7 热力图
    plt.figure(figsize=(20,20))#28个特征，调大画布防止数字重叠
    sb.heatmap(
        data=df.corr(),#传入相关系数矩阵
        cmap='coolwarm',
        annot=True,#显示数字
        fmt='.2f',

        
    )
    plt.title('Heatmap of V1 to V28')
    plt.savefig(os.path.join(graphs_path,'07heat.png'))
    plt.close()
    #3.7.1 分析一
    #图中重点观察和Class Time Amount相关的，
    #其中V3 V11 V15 V25都和Time负相关，特别是V3，高达-0.42
    #V1 V2 V3 V5和Amount负相关，V2和V5最显著。V6 V7 V20和Amount正相关，V7和V20最显著。
    #V3 V7 V10 V12 V14 V16 V17和Class负相关，V14和17最显著。
    
    #3.7.2 分析二
    #图中再观察V和V的分布差异。V14和V17的小提琴图
    sb.violinplot(
        df.assign(Class=df['Class'].map({
            0:'normal',
            1:'Fraud'})
            ),
        x='V14',
        y='Class',
        hue='Class',
        common_norm=False
        )
    plt.title('Violinplot of V14 between Normal and Fruadulent Transactions')
    plt.xticks(np.arange(-30,20,1),rotation=90)#太拥挤了，字旋转90度
    plt.savefig(os.path.join(graphs_path,'08vi.png'))
    plt.close()

    sb.violinplot(
        df.assign(Class=df['Class'].map({
        0:'normal',
        1:'Fraud'})
        ),
        x='V17',
        y='Class',
        hue='Class',
        common_norm=False
        )
    plt.title('Violinplot of V17 between Normal and Fruadulent Transactions')
    plt.xticks(np.arange(-30,20,1),rotation=90)
    plt.savefig(os.path.join(graphs_path,'09vi.png'))
    plt.close()
    
    #观察Class Amount和以上所有V之间的关系
    #由于样本太多，直接画图会花很久，进行抽样，这里筛选出所有诈骗和与之相同数量的正常，让二者数量近似
    #实际上完整和抽样的pariplot都画了。完整的pairplot更适合做特征方程，更反映现实世界的真实情况，因为诈骗是极少数事件。所以下方代码画出的图请只做参考
    fruad_lens=len(df[df['Class']==1])
    normal_samples=df[df['Class']==0].sample(fruad_lens,random_state=42)
    fraud_samples=df[df['Class']==1].sample(fruad_lens,random_state=42)
    df_sampled=pd.concat([normal_samples,fraud_samples])
    selected_features=['Class','Amount','V2','V3','V5','V7','V14','V17','V20']
    sb.pairplot(
        df_sampled[selected_features].assign(Class=df_sampled['Class'].map({
        0:'normal',
        1:'Fraud'})
        ),
        hue='Class',
        corner=True,#只画左下角
        diag_kind='kde'#对角线 默认是auto
    )
    plt.title('Pairplot among Class,Amount,V2,V3,V5,V7,V14,V17,V20')
    plt.savefig(os.path.join(graphs_path,'10pair_sampled.png'))
    plt.close()

dataset_eda()
