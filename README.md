<<<<<<< HEAD
# Animal Pattern Recognition Agent

مشروع تعليمي لتصنيف صور الحيوانات باستخدام مفاهيم **Pattern Recognition** التقليدية قبل استخدام Deep Learning. يعتمد baseline على `HOG + Color Histograms + LBP`، ثم يدرّب ويقارن `DummyClassifier` و`k-NN` و`Gaussian Naive Bayes` و`Decision Tree` و`Linear/RBF SVM` و`Logistic Regression` و`Random Forest`.

## التحليل والافتراضات

المسألة **Supervised multiclass classification**. الصورة هي Pattern، وتمثل نقطة في `Feature Space` بعد استخراج الخصائص. المتغير المدخل هو الصورة، والمتغير الهدف هو اسم المجلد الذي تنتمي إليه الصورة. عدد الفئات يُكتشف تلقائيًا من مجلدات البيانات، لذلك يمكن إضافة فئات دون تعديل الكود.

الـ pipeline هو:

```text
Image file → validation/RGB → resize + letterbox + [0,1] normalization
           → HOG + color histogram + LBP
           → StandardScaler داخل Pipeline عند الحاجة
           → CV/GridSearch على train فقط
           → classifier → probabilities → confidence threshold → decision
```

يستخدم النظام `test` منفصلًا للتقييم النهائي. لا توجد نتائج مرفقة مسبقًا لأن النتائج تعتمد على البيانات التي يضعها المستخدم. مجلد `data/` في النسخة الأولية فارغ عمدًا، ويمكن استخدام أي Dataset مرخّصة تسمح بالاستخدام المطلوب مع ذكر مصدرها وترخيصها.

## هيكل البيانات

```text
data/
├── train/cat/*.jpg
├── train/dog/*.jpg
├── validation/cat/*.jpg   # اختياري في النسخة الحالية
└── test/cat/*.jpg
```

يجب أن تحتوي `train` و`test` على نفس أسماء الفئات. الصور التالفة تُتجاهل أثناء الاكتشاف. الصور تُحوّل إلى RGB، وتُحافظ النسبة باستخدام letterbox بدل التشويه المباشر.

## التثبيت من الصفر

```bash
cd animal_pattern_agent
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

ضع صورك داخل بنية `data/`، مع فصل الصور إلى `train` و`test`. لا تضع نسخًا متشابهة جدًا من الصورة نفسها في المجموعتين حتى لا يحدث Data Leakage.

## التدريب والتقييم

```bash
python main.py train --data data --model models/animal_agent.joblib --classifier linear_svm
```

أثناء التدريب تتم مقارنة المصنفات باستخدام Stratified 3-Fold Cross-Validation. يتم اختيار إعدادات Grid Search من بيانات التدريب فقط. إذا وُجد `data/test`، يُنشأ `reports/evaluation.json` و`reports/confusion_matrix.png` للتقييم النهائي.

لتجربة مصنف آخر:

```bash
python main.py train --data data --model models/rbf_svm.joblib --classifier rbf_svm
```

## التنبؤ بصورة واحدة

```bash
python main.py predict --model models/animal_agent.joblib --image path/to/animal.jpg
```

الناتج يكون بصيغة JSON، مثل:

```json
{
  "predicted_class": "cat",
  "confidence": 0.87,
  "top_k_predictions": [
    {"class": "cat", "probability": 0.87},
    {"class": "tiger", "probability": 0.08},
    {"class": "dog", "probability": 0.03}
  ],
  "decision_status": "accepted"
}
```

إذا كانت أعلى احتمالية أقل من `0.60` تكون الحالة `uncertain`. هذه الثقة هي احتمال المصنف وقد لا تكون calibrated. يمكن إضافة `CalibratedClassifierCV` كتحسين لاحق. آلية الرفض الحالية بسيطة، وقد تقبل صورة خارج الفئات إذا كانت تشبه إحدى الفئات المعروفة.

## واجهة Streamlit

```bash
streamlit run src/app.py
```

ترفع الواجهة صورة، وتعرض الفئة، والثقة، وTop-3، ورسمًا لاحتمالات الفئات، ومقارنة Cross-Validation.

## الاختبارات

```bash
pytest -q
```

الاختبارات الحالية تتحقق من augmentation، وأبعاد الخصائص، وعقد `AnimalRecognitionAgent.predict`. وهي لا تدّعي قياس جودة Dataset حقيقية.

## المفاهيم الأكاديمية

`k-NN` هو distance-based وnonparametric، بينما SVM وLogistic Regression يتعلمان decision boundaries من بيانات التدريب. `Decision Tree` يبني حدودًا متقطعة، و`Random Forest` يخفف حساسية شجرة واحدة. `PCA` مناسب لفهم بنية `Feature Space` أو تقليل الأبعاد، لكنه لا يضمن تحسين الأداء. `Confusion Matrix` توضح الفئات التي يخلط بينها النموذج. Precision يقيس دقة التنبؤات لفئة، وRecall يقيس استرجاع أمثلة الفئة، وF1 يوازن بينهما.

التصنيف هنا supervised لأن الصور تحمل labels. يمكن إضافة K-Means كتجربة unsupervised، لكنه ينتج clusters بلا أسماء فئات مضمونة ولا يستبدل التصنيف المراقب. يحدث overfitting عندما يحفظ النموذج تفاصيل train، ويحدث underfitting عندما تكون الخصائص أو الحدود بسيطة جدًا. يتحسن generalization ببيانات متنوعة، وضبط صحيح، ومنع تسريب test.

## القيود والتطوير

الأداء يتأثر بجودة الصور، وتوازن الفئات، وخلفية الصورة، وتشابه بيانات التشغيل مع التدريب. يمكن تحسين المشروع بإضافة validation split صريح، معايرة الاحتمالات، إزالة التكرار بالبصمات، `SelectKBest` أو PCA، وتجربة Transfer Learning كامتداد اختياري. لا يدّعي النظام التعرف على حيوان خارج الفئات التي درّب عليها.

## النسخة النهائية الموصى بها

النسخة النهائية تستخدم `ResNet18 Transfer Learning` لاستخراج Embeddings بصرية، ثم `Linear SVM` للتصنيف. هذا النموذج أدق من baseline التقليدي للصور العامة. تم تدريبه على 200 صورة لكل فئة، مع 50 صورة اختبار مستقلة لكل فئة. حقق النموذج النهائي 94 من 100 على مجموعة الاختبار المستخدمة في المشروع.

لتدريب النموذج النهائي:

```powershell
python main.py train --data data --model models/animal_agent_transfer.joblib --classifier transfer_svm
```

أول تشغيل يحتاج إلى اتصال بالإنترنت لتنزيل أوزان `ResNet18` pretrained. بعد تنزيلها يمكن إعادة الاستخدام من cache المحلي.

لتجربة النموذج النهائي من الطرفية:

```powershell
python main.py predict --model models/animal_agent_transfer.joblib --image "path\\to\\animal.jpg"
```

ولتشغيل الواجهة:

```powershell
python -m streamlit run src\\app.py
```

تبدأ الواجهة تلقائيًا من `models/animal_agent_transfer.joblib`. النموذج مدرب حاليًا على `cat` و`dog` فقط. إضافة فئات أخرى تحتاج صورًا كافية لكل فئة ثم إعادة التدريب.
=======
# Animal_Recognition
>>>>>>> 46108c9d3fe75fa747eeba0d9acd51a1a3efb798
