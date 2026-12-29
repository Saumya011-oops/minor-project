"""Report text and structure. Rendered by report_build.py into PDF (via Chrome) and DOCX.

Block types:
  ("h1", title) chapter heading (new page)     ("h2", title)  ("h3", title)
  ("p", text)  paragraph; **bold**, *italic*, {fig:id} {tab:id} {cite:key}
  ("ul", [items]) ("ol", [items])
  ("fig", id, path, caption, width 0-1)        ("figrow", id, [paths], caption)
  ("table", id, caption, header, rows, col_widths_or_None)
  ("eq", text, number)                          ("break",)
"""

TITLE = "AI-Based Plant Disease Severity Prediction for Tomato Leaves"
SUBTITLE = "Disease classification, lesion segmentation and severity estimation with a web interface"
STUDENTS = [("Saumya Thacker", "23BCP340"), ("Hiren Prajapati", "23BCP317")]
GUIDE = "Dr. Meera Khanna"
GUIDE_DESIG = "[Designation]"
DEPT = "Department of Computer Science and Engineering"
YEAR = "2026"

A = "../assets/"

ABSTRACT = [
    "Tomato growers lose a large share of their crop to leaf diseases, and the decision that matters in the "
    "field is not only *which* disease is present but *how much* of the leaf it has already taken. This project "
    "builds a complete system that takes one photograph of a tomato leaf and returns the likely disease, a "
    "confidence score, the percentage of leaf area that is diseased, a severity class and a short action plan, "
    "all through a web application.",

    "The work started from the usual approach of training a MobileNetV2 classifier on PlantVillage, a large set "
    "of lab photographs. That model reached 93.5% on lab images but only 28.0% on real field photographs, so "
    "most of the project went into closing this gap honestly. We assembled three independent field datasets "
    "(PlantDoc, CCMT and PlantSeg), removed near-duplicate photos across splits with perceptual hashing, used "
    "field validation data for every model choice and scored each test set only once. Domain-balanced "
    "fine-tuning of two modern backbones, DINOv2-S and ConvNeXt-T, combined as an equal-weight ensemble, "
    "raised mean field accuracy to 78.1% (PlantDoc 65.4%, CCMT 87.4%, PlantSeg 81.6%) while keeping 99.2% on "
    "lab images. The lab-to-field gap fell from 65.5 to 21.1 percentage points.",

    "For severity, a U-Net with a ResNet34 encoder trained on human lesion masks from PlantSeg reached a Dice "
    "score of 71.5% (IoU 55.7%) on 133 held-out field photographs, against 29.2% for the colour-threshold "
    "pipeline used in the first milestone. Leaf area is measured with SAM 2, prompted with points inside the "
    "detected lesions. Severity, computed as lesion area divided by leaf area, falls within one class of the "
    "human-mask reference for 90% of field photographs, and healthy leaves are correctly read as below 1% "
    "severity in 100% of lab and 91% of field cases. The models are served by a FastAPI backend and a React "
    "frontend that also records every scan and collects corrections for future training. The report ends with "
    "the remaining limits, chiefly cluttered web photographs and the lack of smartphone images from local farms.",
]
KEYWORDS = ("tomato leaf disease; domain shift; DINOv2; ConvNeXt; U-Net; Segment Anything (SAM 2); "
            "severity estimation; PlantVillage; PlantDoc; web application")

ACK = [
    "We are grateful to our guide, {guide}, {desig}, {dept}, for steering this project through every milestone. "
    "Her early insistence that we test on real field photographs, and not only on PlantVillage, shaped the "
    "direction of the whole work.",
    "We thank the {dept} and the School of Technology, Pandit Deendayal Energy University, for the academic "
    "environment and facilities. We also thank the teams who released the PlantVillage, PlantDoc, CCMT and "
    "PlantSeg datasets, and the developers of PyTorch, timm, segmentation-models-pytorch and SAM 2, whose open "
    "work made this project possible on a student laptop.",
    "AI assistants were used as supporting tools for coding help, figure generation and language editing; the "
    "experiments, results and conclusions were checked by us, and we remain responsible for them.",
    "Finally, we thank our families and friends for their patience and support throughout the semester.",
]

ABBR = [
    ("API", "Application Programming Interface"), ("BCE", "Binary Cross-Entropy"),
    ("CCMT", "Cashew, Cassava, Maize and Tomato dataset (Ghana)"), ("CNN", "Convolutional Neural Network"),
    ("dHash", "Difference hash (perceptual image hash)"), ("DINOv2", "Self-supervised Vision Transformer family (Meta AI)"),
    ("F1", "Harmonic mean of precision and recall"), ("FN / FP / TP", "False negative / false positive / true positive"),
    ("IoU", "Intersection over Union (Jaccard index)"), ("JSON", "JavaScript Object Notation"),
    ("MAE", "Mean Absolute Error"), ("MPS", "Metal Performance Shaders (Apple GPU backend for PyTorch)"),
    ("PV", "PlantVillage dataset"), ("r", "Pearson correlation coefficient"),
    ("ReLU", "Rectified Linear Unit"), ("REST", "Representational State Transfer"),
    ("SAM 2", "Segment Anything Model 2"), ("SPA", "Single-Page Application"),
    ("TTA", "Test-Time Augmentation"), ("TYLCV", "Tomato Yellow Leaf Curl Virus"),
    ("U-Net", "Encoder-decoder segmentation network with skip connections"), ("ViT", "Vision Transformer"),
    ("S", "Severity (% of leaf area diseased)"), ("p", "Predicted class probability vector"),
    ("A_lesion, A_leaf", "Lesion and leaf areas in pixels"),
]

REFS = {
    # key: full IEEE-style reference. Sorted alphabetically by first author when rendered.
    "bock": 'C. H. Bock, J. G. A. Barbedo, E. M. Del Ponte, D. Bohnenkamp and A.-K. Mahlein, "From visual estimates to fully automated sensor-based measurements of plant disease severity: status and challenges for improving accuracy," <i>Phytopathology Research</i>, vol. 2, art. 9, 2020.',
    "ferentinos": 'K. P. Ferentinos, "Deep learning models for plant disease detection and diagnosis," <i>Computers and Electronics in Agriculture</i>, vol. 145, pp. 311&ndash;318, 2018.',
    "he": 'K. He, X. Zhang, S. Ren and J. Sun, "Deep residual learning for image recognition," in <i>Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)</i>, 2016, pp. 770&ndash;778.',
    "hughes": 'D. P. Hughes and M. Salath&eacute;, "An open access repository of images on plant health to enable the development of mobile disease diagnostics," arXiv:1511.08060, 2015.',
    "iakubovskii": 'P. Iakubovskii, "Segmentation Models Pytorch," GitHub repository, 2019. [Online]. Available: https://github.com/qubvel-org/segmentation_models.pytorch',
    "kirillov": 'A. Kirillov <i>et al.</i>, "Segment anything," in <i>Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)</i>, 2023, pp. 4015&ndash;4026.',
    "liu": 'Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell and S. Xie, "A ConvNet for the 2020s," in <i>Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)</i>, 2022, pp. 11976&ndash;11986.',
    "loshchilov": 'I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in <i>Proc. Int. Conf. Learning Representations (ICLR)</i>, 2019.',
    "mensah": 'P. K. Mensah <i>et al.</i>, "CCMT: Dataset for crop pest and disease detection," <i>Data in Brief</i>, vol. 49, art. 109306, 2023.',
    "mohanty": 'S. P. Mohanty, D. P. Hughes and M. Salath&eacute;, "Using deep learning for image-based plant disease detection," <i>Frontiers in Plant Science</i>, vol. 7, art. 1419, 2016.',
    "oquab": 'M. Oquab <i>et al.</i>, "DINOv2: Learning robust visual features without supervision," <i>Transactions on Machine Learning Research</i>, 2024. arXiv:2304.07193.',
    "paszke": 'A. Paszke <i>et al.</i>, "PyTorch: An imperative style, high-performance deep learning library," in <i>Advances in Neural Information Processing Systems (NeurIPS)</i>, vol. 32, 2019.',
    "ravi": 'N. Ravi <i>et al.</i>, "SAM 2: Segment anything in images and videos," arXiv:2408.00714, 2024.',
    "ronneberger": 'O. Ronneberger, P. Fischer and T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," in <i>Medical Image Computing and Computer-Assisted Intervention (MICCAI)</i>, LNCS vol. 9351, 2015, pp. 234&ndash;241.',
    "sandler": 'M. Sandler, A. Howard, M. Zhu, A. Zhmoginov and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in <i>Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)</i>, 2018, pp. 4510&ndash;4520.',
    "savary": 'S. Savary, L. Willocquet, S. J. Pethybridge, P. Esker, N. McRoberts and A. Nelson, "The global burden of pathogens and pests on major food crops," <i>Nature Ecology &amp; Evolution</i>, vol. 3, pp. 430&ndash;439, 2019.',
    "singh": 'D. Singh, N. Jain, P. Jain, P. Kayal, S. Kumawat and N. Batra, "PlantDoc: A dataset for visual plant disease detection," in <i>Proc. 7th ACM IKDD CoDS and 25th COMAD</i>, 2020, pp. 249&ndash;253.',
    "wang": 'S. Wang <i>et al.</i>, "Advances in deep learning applications for plant disease and pest detection: A review," <i>Remote Sensing</i>, vol. 17, no. 4, art. 698, 2025, doi: 10.3390/rs17040698.',
    "wei": 'T. Wei, Z. Chen, X. Yu, S. Chapman, P. Melloy and Z. Huang, "PlantSeg: A large-scale in-the-wild dataset for plant disease segmentation," arXiv:2409.04038, 2024.',
    "wightman": 'R. Wightman, "PyTorch Image Models (timm)," GitHub repository, 2019. [Online]. Available: https://github.com/huggingface/pytorch-image-models',
    "xiang": 'W. Xiang, Z. Du, X. Liu, Z. Lu and Y. Yin, "Research on the method of crop pest and disease recognition based on the improved YOLOv7-U-Net combined network," <i>Applied Sciences</i>, vol. 15, no. 9, art. 4864, 2025, doi: 10.3390/app15094864.',
}

B = []
add = B.append

# ---------------------------------------------------------------- CHAPTER 1
add(("h1", "Chapter 1: Introduction"))
add(("h2", "1.1 Background"))
add(("p", "Tomato is one of the most widely grown vegetable crops in India and worldwide, and it is also one of "
     "the most disease-prone. Fungal diseases such as early blight and Septoria leaf spot, the oomycete that "
     "causes late blight, bacterial spot and viral diseases such as tomato yellow leaf curl virus (TYLCV) all "
     "start on the leaves. A global survey of crop health experts estimated that pathogens and pests cause "
     "yield losses of roughly 17% to 30% in the five major food crops {cite:savary}. For a small grower, an "
     "outbreak noticed a few days late can mean losing a whole bed of plants."))
add(("p", "In practice, diagnosis is still done by eye, by the farmer or by an extension worker. Two questions "
     "need answers: *which* disease is on the leaf, and *how severe* it is. The second question decides what "
     "to do. A leaf with a few spots of Septoria calls for removing that leaf and watching the plant; a leaf "
     "that is half covered calls for removing the plant or spraying the bed. Plant pathologists measure "
     "severity as the percentage of leaf area that shows symptoms, and visual estimates of this number are "
     "known to be inconsistent between raters {cite:bock}."))
add(("p", "Deep learning has made the first question look easy. Classifiers trained on PlantVillage "
     "{cite:hughes}, a public set of about 54,000 leaf photographs taken on a plain background, regularly "
     "report accuracies above 99% {cite:mohanty}, {cite:ferentinos}. The catch is that these photographs look "
     "nothing like a phone picture taken in a field ({fig:labfield}). When the same models are tested on "
     "photographs from other sources, accuracy drops sharply; Mohanty et al. already reported a fall to about "
     "31% in their original study {cite:mohanty}."))
add(("fig", "labfield", A + "figs/lab_vs_field.png",
     "The same diseases photographed in the lab (PlantVillage, top) and in the field (PlantDoc, bottom)", 1.0))
add(("h2", "1.2 Problem Statement"))
add(("p", "Given a single colour photograph of a tomato leaf taken under uncontrolled conditions, the system "
     "must (i) identify the disease or confirm that the leaf is healthy, (ii) measure the fraction of the leaf "
     "area that is diseased, (iii) convert this into a severity class, and (iv) present the result with "
     "practical next steps through a web interface usable on a phone or laptop."))
add(("p", "The difficulty is that labelled data with the right properties does not exist in one place. "
     "PlantVillage has many labels but only lab photographs and no severity information. Field datasets are "
     "small, noisy and use different class names. Pixel-level lesion masks, which are needed to measure "
     "severity, are rare. A model that is accurate on lab images but fails on field images is not useful to a "
     "grower, so the problem has to be framed and evaluated on field photographs from the start."))
add(("h2", "1.3 Motivation and Significance"))
add(("ul", [
    "**Practical:** early, specific advice can prevent losses; telling a grower that 11% of a leaf shows late "
    "blight and that it can spread through a bed in days is more useful than a bare disease name.",
    "**Technical:** the lab-to-field gap is the best-known weakness of plant disease models. Measuring it "
    "honestly and reducing it is a real engineering problem, not an exercise in pushing a lab benchmark "
    "from 99.1% to 99.4%.",
    "**Academic:** the faculty's reference papers {cite:xiang}, {cite:wang} use segmentation to quantify "
    "disease and name generalisation to field conditions as an open challenge; this project tests those ideas "
    "under a stricter cross-dataset protocol.",
    "**Beneficiaries:** small growers, agricultural extension workers and students; the corrected scans "
    "collected by the app also become training data for later versions.",
]))
add(("h2", "1.4 Aim"))
add(("p", "To design, build and evaluate an end-to-end system that identifies tomato leaf diseases from a "
     "photograph, estimates disease severity as a percentage of leaf area, and delivers both through a web "
     "application, with accuracy reported on field photographs that the models have never seen."))
add(("h2", "1.5 Objectives"))
add(("table", "obj", "Project objectives", ["No.", "Objective", "Status"], [
    ["O1", "Build a tomato disease classifier on PlantVillage and measure its lab and field accuracy", "Completed"],
    ["O2", "Collect and clean field datasets with leak-free train/validation/test splits", "Completed"],
    ["O3", "Reduce the lab-to-field accuracy gap and compare backbones and training recipes", "Completed"],
    ["O4", "Segment diseased tissue and compare unsupervised and supervised methods against human masks", "Completed"],
    ["O5", "Measure leaf area and compute severity %, validated against a human-mask reference", "Completed"],
    ["O6", "Develop a web application with advice, a scan journal and a feedback loop", "Completed"],
    ["O7", "Collect our own smartphone field photographs", "Pipeline ready; collection pending"],
], [0.08, 0.7, 0.22]))
add(("h2", "1.6 Scope and Assumptions"))
add(("ul", [
    "**Crop:** tomato only. The faculty outline also lists potato and corn; these are left for future work so "
    "that one crop could be done properly.",
    "**Classes:** ten PlantVillage tomato classes: bacterial spot, early blight, late blight, leaf mould, "
    "Septoria leaf spot, spider mites, target spot, TYLCV, tomato mosaic virus and healthy.",
    "**Input:** one RGB photograph, ideally with one leaf filling most of the frame. Whole-plant photographs "
    "are accepted, but severity then refers to the leaves the model finds.",
    "**Field data:** public field datasets (PlantDoc, CCMT, PlantSeg) stand in for smartphone photographs, "
    "which have not yet been collected in sufficient numbers.",
    "**Hardware:** all training and inference ran on a MacBook Air M2 with 8 GB unified memory; no cloud GPU "
    "was used.",
    "**Advice:** the action plan is general agronomic guidance and is not a substitute for a local expert.",
]))
add(("h2", "1.7 Contributions"))
add(("ul", [
    "A leak-free evaluation protocol across three independent field datasets, with near-duplicate removal and "
    "validation-only model selection.",
    "A field classifier (DINOv2-S + ConvNeXt-T ensemble) that improves mean field accuracy from 28.0% to 78.1%.",
    "A supervised lesion U-Net (Dice 71.5% on field photographs) and a SAM 2 leaf-mask method that together "
    "give severity within one class of the reference for 90% of photographs.",
    "A working web application, “Leaf Ledger”, with safety checks, measured-severity advice and a "
    "correction loop.",
    "A record of what did *not* work (paste augmentation, leaf crops, tuned ensemble weights), which is as "
    "useful as the final numbers.",
]))
add(("h2", "1.8 Report Organisation"))
add(("p", "Chapter 2 reviews related work and identifies the gap. Chapter 3 describes the datasets and the "
     "methods for classification, segmentation and severity. Chapter 4 covers the implementation, training "
     "set-up and the web application. Chapter 5 presents and discusses the results, including a comparison "
     "with the reference papers. The report closes with conclusions, future work, appendices and references."))

# ---------------------------------------------------------------- CHAPTER 2
add(("h1", "Chapter 2: Literature Survey"))
add(("h2", "2.1 Deep Learning for Plant Disease Classification"))
add(("p", "Mohanty et al. {cite:mohanty} trained AlexNet and GoogLeNet on PlantVillage and reported 99.35% "
     "accuracy, which made image-based diagnosis look solved. In the same paper, however, accuracy on images "
     "collected from other sources fell to about 31%. Ferentinos {cite:ferentinos} trained several CNNs on a "
     "larger set of 87,848 images and reached 99.53%, again noting weaker results on field images. Lightweight "
     "networks such as MobileNetV2 {cite:sandler} are popular for this task because they can run on phones; "
     "our first milestone used it for the same reason."))
add(("h2", "2.2 Field Datasets and the Domain Gap"))
add(("p", "PlantDoc {cite:singh} collected 2,598 web images of 13 plant species in real settings and showed "
     "that models trained only on PlantVillage perform poorly on them, while training on field images helps "
     "considerably. CCMT {cite:mensah} provides photographs of cashew, cassava, maize and tomato taken on farms "
     "in Ghana, with tomato classes that only partly match PlantVillage. PlantSeg {cite:wei} is a recent "
     "in-the-wild segmentation dataset with pixel-level lesion masks drawn by annotators; its tomato subset is "
     "the only public source of human lesion masks on field photographs that we found. Wang et al. "
     "{cite:wang} review the field and identify generalisation to real conditions as a key open problem: most "
     "of the 90%&ndash;99% results they list come from lab or same-source tests, and field results are "
     "noticeably lower."))
add(("h2", "2.3 Modern Backbones"))
add(("p", "ConvNeXt {cite:liu} modernises the ResNet design with larger kernels and transformer-style training "
     "and is strong when pre-trained on ImageNet-22k. DINOv2 {cite:oquab} trains Vision Transformers without "
     "labels on 142 million curated images; its features transfer well to new domains with little "
     "fine-tuning. Because they learn from far more varied images than PlantVillage, both are natural "
     "candidates for reducing the domain gap. We use the timm library {cite:wightman} for both."))
add(("h2", "2.4 Lesion Segmentation and Severity"))
add(("p", "U-Net {cite:ronneberger} is the standard encoder-decoder network for pixel-level segmentation; "
     "skip connections carry fine detail from the encoder to the decoder, which matters for small lesions. "
     "Using a pre-trained ResNet {cite:he} as the encoder is a common way to train it on small datasets "
     "{cite:iakubovskii}. Xiang et al. {cite:xiang}, one of the faculty's reference papers, combine an improved "
     "YOLOv7 detector with a U-Net and report a Dice score of 91.76% for lesion segmentation on 10,000 "
     "photographs collected with one camera in one region, split randomly into train and test. Bock et al. "
     "{cite:bock} review severity measurement and argue that image-based estimates are more repeatable than "
     "visual scores, provided the leaf and the lesion are both segmented well."))
add(("h2", "2.5 Foundation Models for Segmentation"))
add(("p", "Segment Anything (SAM) {cite:kirillov} and its successor SAM 2 {cite:ravi} produce object masks "
     "from simple prompts such as a point or a box, without training on the target domain. They do not know "
     "what a disease is, but they are good at outlining a leaf once told where it is. This makes them a "
     "practical way to get the leaf area, which is the denominator of the severity formula and which no "
     "public field dataset annotates."))
add(("h2", "2.6 Summary of Related Work"))
add(("table", "lit", "Summary of the most relevant literature",
     ["Work", "Data", "Method", "Reported result", "Limitation for our problem"], [
    ["Mohanty et al. 2016 [{cite:mohanty}]", "PlantVillage", "AlexNet, GoogLeNet", "99.35% (lab)", "~31% on other images"],
    ["Ferentinos 2018 [{cite:ferentinos}]", "87,848 images", "VGG and others", "99.53%", "mostly lab-style data"],
    ["Singh et al. 2020 [{cite:singh}]", "PlantDoc (web)", "CNN classifiers", "large gain from field training", "small, noisy, no masks"],
    ["Xiang et al. 2025 [{cite:xiang}]", "own 10k photos", "YOLOv7 + U-Net", "Dice 91.76%", "same-source test split"],
    ["Wang et al. 2025 [{cite:wang}]", "review", "survey of DL methods", "90&ndash;99% mostly lab", "names field generalisation as open"],
    ["Wei et al. 2024 [{cite:wei}]", "PlantSeg", "segmentation benchmark", "human lesion masks", "no leaf masks, no severity"],
    ["Ravi et al. 2024 [{cite:ravi}]", "SA-V", "SAM 2 promptable masks", "zero-shot masks", "needs prompts; not disease-aware"],
], [0.2, 0.15, 0.18, 0.2, 0.27]))
add(("h2", "2.7 Research Gap"))
add(("p", "Three gaps stood out from the survey and from our own first milestone:"))
add(("ol", [
    "**Evaluation.** Most high accuracies come from tests drawn from the same source as training. Few student "
    "or published projects report results on several independent field datasets with near-duplicates removed.",
    "**Severity on field photographs.** Severity is usually shown qualitatively, or measured on lab leaves "
    "against a plain background. A quantitative check against human lesion masks on field photographs is rare.",
    "**From model to user.** Many works stop at a metric. Few connect the measured severity to concrete advice, "
    "safety checks for bad inputs and a way to collect corrected labels.",
]))
add(("p", "This project addresses all three within the scope of one crop. We do not claim that no one has "
     "done any of these individually; our contribution is putting them together and measuring each part "
     "honestly."))

# ---------------------------------------------------------------- CHAPTER 3
add(("h1", "Chapter 3: Methodology"))
add(("h2", "3.1 Overall Approach"))
add(("p", "The project was run as a series of milestones set with our guide, each ending in a measured result. "
     "{fig:method} shows the overall flow. The faculty later grouped the remaining work into four tasks: "
     "domain comparison of the classifier (Tasks 1&ndash;2), lesion segmentation with human masks (Task 3) and "
     "severity estimation with a foundation model for the leaf (Task 4)."))
add(("fig", "method", A + "diagrams/method_n_leaf.png", "Overall methodology, from data to deployment", 0.9))
add(("h2", "3.2 Datasets"))
add(("p", "Four public datasets were used ({tab:data}, {fig:datamix}). PlantVillage provides the lab images "
     "and the ten class labels. PlantDoc, CCMT and PlantSeg are the field datasets. PlantSeg also provides "
     "pixel-level lesion masks, which made the supervised segmentation work in Task 3 possible."))
add(("table", "data", "Datasets used in the project", ["Dataset", "Type", "Tomato classes", "Images used", "Role"], [
    ["PlantVillage [{cite:hughes}]", "Lab, plain background", "10", "18,160", "training, lab test"],
    ["PlantDoc [{cite:singh}]", "Web photos, cluttered", "9", "710", "field train / val / test"],
    ["CCMT [{cite:mensah}]", "Farm photos, Ghana", "4 mapped (+1 excluded)", "4,339", "field train / val / test"],
    ["PlantSeg [{cite:wei}]", "Field photos + lesion masks", "7", "649 (cls), 657 (seg)", "field cls; segmentation"],
], [0.2, 0.22, 0.18, 0.18, 0.22]))
add(("fig", "datamix", A + "figs/data_mix_leaf.png",
     "Class distribution of PlantVillage tomato (left) and the leak-free splits of the field datasets (right)", 1.0))
add(("p", "Class names do not match across datasets. {tab:map} shows how CCMT labels were mapped. CCMT does "
     "not separate early and late blight, so its “leaf blight” photographs were given a *set* label "
     "{Early blight, Late blight}: a prediction of either is counted as correct, and the loss described in "
     "Section 3.4 rewards probability on either class. Verticillium wilt has no PlantVillage counterpart and "
     "was excluded."))
add(("table", "map", "Mapping of CCMT tomato labels to PlantVillage classes",
     ["CCMT label", "Mapped to", "Note"], [
    ["healthy", "Healthy", "exact"],
    ["septoria leaf spot", "Septoria leaf spot", "exact"],
    ["leaf curl", "Yellow leaf curl virus", "the West African leaf curl complex is TYLCV-type begomovirus"],
    ["leaf blight", "{Early blight, Late blight}", "set label; CCMT does not separate the two"],
    ["verticillium wilt", "excluded", "no matching class"],
], [0.25, 0.3, 0.45]))
add(("h2", "3.3 Data Cleaning and Leak-Free Splits"))
add(("p", "Web datasets contain the same photograph many times, often resized or re-compressed. If one copy "
     "lands in training and another in testing, accuracy is inflated. This happened to us: our first PlantDoc "
     "result of 42.4% included 11 test images that were near-copies of training images. From then on every "
     "dataset was cleaned in the same way:"))
add(("ol", [
    "Exact duplicates were found with MD5 file hashes and near-duplicates with a 64-bit difference hash "
    "(dHash); two images within 4 bits of each other were treated as the same photograph.",
    "Groups of duplicates were kept together on one side of every split. Groups that appeared under two "
    "different class labels (90 pairs in CCMT) were dropped as ambiguous.",
    "Each field training set was split again: 15% became *field validation*, used to choose the epoch, "
    "threshold, test-time augmentation and ensemble weights.",
    "Each *test* set was scored once, after all choices were fixed. Test images were also checked against all "
    "field training images, not only against their own dataset.",
]))
add(("fig", "protocol", A + "diagrams/protocol_leaf.png", "Evaluation protocol and split sizes", 1.0))
add(("h2", "3.4 Disease Classification"))
add(("h3", "3.4.1 Baseline: MobileNetV2 on PlantVillage"))
add(("p", "The first milestone fine-tuned an ImageNet-pre-trained MobileNetV2 on PlantVillage tomato at "
     "224 &times; 224 pixels, first with a frozen backbone and then with the top layers unfrozen, using class "
     "weights for imbalance. Milestone 2 added stronger colour and crop augmentation."))
add(("h3", "3.4.2 Adding Field Data"))
add(("p", "Experiment E4 continued training the baseline on PlantDoc-train plus background-removed leaf "
     "images; E5 added CCMT and PlantSeg training images and introduced the set-valued loss. Step S1 then "
     "unfroze the whole network and sampled each training batch so that every domain was represented in fixed "
     "proportions (34% PlantVillage, 22% each for PlantDoc, CCMT and PlantSeg), with class sampling weights "
     "proportional to n<sup>-0.7</sup>, AdamW {cite:loshchilov} with cosine decay and label smoothing of 0.1."))
add(("p", "For a training image with allowed label set Y (one class for most images, two for CCMT leaf "
     "blight) and predicted probabilities p, the loss is"))
add(("eq", "L = (1 &minus; &epsilon;) &middot; [ &minus;log &Sigma;<sub>c&isin;Y</sub> p<sub>c</sub> ] + &epsilon; &middot; [ &minus;(1/K) &Sigma;<sub>c=1..K</sub> log p<sub>c</sub> ],&nbsp;&nbsp; &epsilon; = 0.1, K = 10", "3.1"))
add(("h3", "3.4.3 Modern Backbones and Ensemble"))
add(("p", "With the S1 recipe fixed, the MobileNetV2 backbone was replaced by DINOv2-S/14 (a 22 M-parameter "
     "ViT) and ConvNeXt-T (28 M parameters), both trained in PyTorch for 16 epochs of 400 steps with batch 32. "
     "The epoch with the best field-validation accuracy was kept. The final classifier averages the softmax "
     "outputs of the two models with equal weights ({fig:ensemble}). Equal weights were chosen deliberately: "
     "weights tuned on the 591 validation images over-fitted, as shown in Chapter 5."))
add(("fig", "ensemble", A + "diagrams/ensemble_n_leaf.png", "Final disease classifier: two backbones, averaged", 0.9))
add(("h2", "3.5 Lesion Segmentation"))
add(("p", "Severity needs a mask of diseased pixels. Four approaches were compared on the same PlantSeg test set:"))
add(("ol", [
    "**Colour rules (Milestone 2).** Leaf pixels are separated from the background with an excess-green index "
    "and Otsu thresholding; within the leaf, k-means in the Lab colour space marks brown, yellow and necrotic "
    "pixels as lesion. No training is needed.",
    "**Pseudo-label U-Net (Milestone 2).** A small U-Net (0.5 M parameters) trained on 800 PlantVillage leaves "
    "using the colour-rule masks as labels.",
    "**Basic U-Net.** A classic four-level U-Net (1.9 M parameters) trained from scratch on the 451 PlantSeg "
    "training images with human masks.",
    "**ResNet34 U-Net.** The same decoder with an ImageNet-pre-trained ResNet34 encoder (24.4 M parameters) "
    "{cite:iakubovskii}, shown in {fig:unet}. A final version was fine-tuned with 698 healthy leaf photographs "
    "added as empty masks, because PlantSeg contains only diseased leaves and the first model marked healthy "
    "leaves as partly diseased.",
]))
add(("fig", "unet", A + "diagrams/unet_leaf.png", "U-Net with a ResNet34 encoder used for lesion segmentation", 1.0))
add(("p", "The supervised U-Nets were trained on random 384 &times; 384 crops with flips, 90&deg; rotations and "
     "colour jitter, using the sum of binary cross-entropy and soft Dice loss:"))
add(("eq", "L<sub>seg</sub> = BCE(y, &#375;) + 1 &minus; (2 &Sigma; y&#375; + 1) / (&Sigma; y + &Sigma; &#375; + 1)", "3.2"))
add(("p", "The probability threshold that turns the output into a mask was chosen on the 73 validation images "
     "(0.45 for the final model)."))
add(("h2", "3.6 Leaf Segmentation with SAM 2"))
add(("p", "No field dataset provides leaf masks, so the leaf area is measured with SAM 2.1 (hiera-small) "
     "{cite:ravi} without any training. The lesion mask tells us where the diseased leaves are: for each "
     "lesion blob larger than 0.05% of the frame (up to 12 blobs), one point prompt is placed inside the blob "
     "and SAM 2 returns candidate masks. The largest good-quality mask that covers less than 90% of the frame "
     "and passes a plant-colour check (at least 25% green pixels) is kept. The leaf region is the union of "
     "these masks and the lesions. For a healthy prediction there are no lesions, so prompts are placed on "
     "green regions instead."))
add(("h2", "3.7 Severity Estimation"))
add(("p", "Severity is the share of the leaf area that is diseased ({fig:severity}):"))
add(("eq", "S = A<sub>lesion</sub> / A<sub>leaf</sub> &times; 100 %", "3.3"))
add(("fig", "severity", A + "diagrams/severity_n_leaf.png",
     "Severity pipeline on a real test photograph, with the actual masks produced by the models", 1.0))
add(("p", "The percentage is mapped to five classes ({tab:sevclass}). The faculty's outline gave 10%, 40% and "
     "70% as examples of low, moderate and high severity; we use finer bands at the low end because early "
     "detection is when action is cheapest. If the classifier says the leaf is healthy, severity is reported "
     "as 0%."))
add(("table", "sevclass", "Severity classes", ["Class", "Leaf area diseased", "Label in the app", "Typical action"], [
    ["0", "below 1%", "Trace", "monitor"],
    ["1", "1% to 10%", "Low", "remove affected leaves, re-check in a week"],
    ["2", "10% to 25%", "Moderate", "remove leaves, consider treatment"],
    ["3", "25% to 50%", "High", "treat; remove badly affected plants"],
    ["4", "50% and above", "Severe", "remove plant; protect neighbours"],
], [0.1, 0.22, 0.2, 0.48]))
add(("h2", "3.8 Advice Generation and Web Application"))
add(("p", "The web application ({fig:arch}) wraps the models in a FastAPI service. Before the models run, the "
     "server checks the file and notes poor lighting or blur. After they run, a rule-based advice module "
     "builds an action plan from four inputs: the disease, the measured severity class, the confidence and "
     "the runner-up class. A late-blight result is marked “act today” because the disease spreads in "
     "days; a low-confidence result is labelled “not sure yet” and asks for a better photograph "
     "instead of recommending treatment. If less than 5% of the image looks like plant tissue, the app says it "
     "could not find a leaf."))
add(("fig", "arch", A + "diagrams/arch_n_leaf.png", "System architecture of the Leaf Ledger web application", 0.92))
add(("h2", "3.9 Evaluation Metrics"))
add(("p", "Classification uses accuracy and macro-averaged F1 per field dataset; the headline *field accuracy* "
     "is the mean of the three dataset accuracies, so that the large CCMT test set does not dominate. "
     "Segmentation uses IoU and Dice computed over all test pixels pooled together (micro average):"))
add(("eq", "IoU = TP / (TP + FP + FN),&nbsp;&nbsp;&nbsp; Dice = 2TP / (2TP + FP + FN)", "3.4"))
add(("p", "Severity is compared with a reference computed by the same leaf method but with the *human* lesion "
     "mask, using the mean absolute error in percentage points, the Pearson correlation r, and the share of "
     "photographs whose severity class matches exactly or within one class."))

# ---------------------------------------------------------------- CHAPTER 4
add(("h1", "Chapter 4: Implementation and Experimental Setup"))
add(("h2", "4.1 Development Environment"))
add(("table", "env", "Hardware and software environment", ["Component", "Details"], [
    ["Hardware", "Apple MacBook Air, M2 chip, 8 GB unified memory, 8-core GPU"],
    ["Operating system", "macOS"],
    ["Language", "Python 3.10 (models, backend); JavaScript (frontend)"],
    ["Deep learning", "TensorFlow 2.16 + tensorflow-metal (Milestones 1&ndash;3); PyTorch 2 with the MPS backend (final models) {cite:paszke}"],
    ["Model libraries", "timm 1.0 (DINOv2, ConvNeXt), segmentation-models-pytorch (U-Net), SAM 2.1"],
    ["Data and analysis", "NumPy, pandas, scikit-learn, Pillow, OpenCV, matplotlib"],
    ["Backend", "FastAPI + Uvicorn"],
    ["Frontend", "React 18 + Vite, plain CSS"],
], [0.25, 0.75]))
add(("p", "Two practical problems shaped the set-up. First, TensorFlow-Metal deadlocked when validation ran "
     "inside the training loop on 8 GB of memory, so the TensorFlow models were trained without in-loop "
     "validation and evaluated separately. Second, the final models moved to PyTorch, where the MPS backend "
     "worked reliably; we found that the channels-last memory format made U-Net training about three times "
     "slower on MPS, so the default layout was used."))
add(("h2", "4.2 Project Organisation"))
add(("table", "files", "Main scripts of the project", ["Script", "Purpose"], [
    ["src/01, 00, 14", "download and verify PlantVillage, PlantDoc, CCMT and PlantSeg"],
    ["src/02&ndash;05", "MobileNetV2 baseline, fine-tuning and evaluation (Milestones 1&ndash;2)"],
    ["src/06, 08", "colour-rule severity pipeline, leaf-segmentation images"],
    ["src/09&ndash;13", "field experiments E4/E5 and leak-free evaluation"],
    ["src/16&ndash;17", "domain-balanced S1 training, selection on field validation"],
    ["src/18&ndash;19", "PyTorch training of DINOv2 / ConvNeXt; ensembling"],
    ["src/20&ndash;21", "paste augmentation and SAM leaf-crop experiments (no gain)"],
    ["src/22&ndash;24, 26", "U-Net training on PlantSeg, comparison report, healthy-negative fine-tune"],
    ["src/25", "SAM 2 severity pipeline and its evaluation"],
    ["webapp/backend", "FastAPI app, inference service, advice module, journal store"],
    ["webapp/frontend", "React single-page app: Diagnose, Journal, Library, The model"],
], [0.28, 0.72]))
add(("h2", "4.3 Classifier Training"))
add(("table", "hyper", "Training settings of the final classifiers", ["Setting", "DINOv2-S/14", "ConvNeXt-T"], [
    ["Pre-training", "LVD-142M, self-supervised", "ImageNet-22k &rarr; 1k"],
    ["Parameters", "22 M", "28 M"],
    ["Input size", "224 &times; 224", "224 &times; 224"],
    ["Optimiser", "AdamW, weight decay 0.05", "AdamW, weight decay 0.05"],
    ["Learning rate (backbone / head)", "3 &times; 10<sup>-5</sup> / 10<sup>-3</sup>", "10<sup>-4</sup> / 10<sup>-3</sup>"],
    ["Schedule", "linear warm-up, cosine decay", "linear warm-up, cosine decay"],
    ["Epochs &times; steps &times; batch", "16 &times; 400 &times; 32", "16 &times; 400 &times; 32"],
    ["Regularisation", "label smoothing 0.1, drop-path 0.1", "label smoothing 0.1, drop-path 0.1"],
    ["Selected epoch (field val)", "13", "12"],
    ["Training time", "about 3 h on the M2 GPU", "about 3.5 h on the M2 GPU"],
], [0.36, 0.32, 0.32]))
add(("p", "{fig:curves} shows the training loss and the field-validation accuracy per epoch. Validation "
     "accuracy rises quickly in the first eight epochs and flattens after that, which is why longer training "
     "did not change the single-model results much."))
add(("fig", "curves", A + "figs/curves_cls_leaf.png", "Training loss and field-validation accuracy of the two backbones", 1.0))
add(("h2", "4.4 Segmentation Training"))
add(("p", "Images were resized once so that the shorter side is 512 pixels, and training used random "
     "384-pixel crops, batch 8, AdamW (learning rate 3 &times; 10<sup>-4</sup> for ResNet34, 10<sup>-3</sup> "
     "for the basic U-Net) and 60 epochs. The best epoch was chosen by validation Dice: epoch 36 for the "
     "ResNet34 U-Net. Training took 67 minutes for the ResNet34 U-Net and 38 minutes for the basic U-Net "
     "({fig:segcurves}). The healthy-negative version was fine-tuned from the ResNet34 model, with 698 healthy "
     "photographs from the field and PlantVillage training sets added as empty masks."))
add(("fig", "segcurves", A + "figs/curves_seg_leaf.png", "Validation Dice during U-Net training", 0.6))
add(("h2", "4.5 Backend API"))
add(("table", "api", "REST endpoints of the backend", ["Endpoint", "Purpose"], [
    ["POST /api/predict", "analyse an uploaded photo; returns disease, top-3, severity, overlay and advice"],
    ["GET /api/history", "list saved scans for the journal"],
    ["POST /api/history/{id}/feedback", "store a user correction; copies the photo to the field-data folder"],
    ["DELETE /api/history/{id}", "delete a scan"],
    ["GET /api/model, /api/stats", "model metrics read from the result files; journal statistics"],
    ["GET /api/diseases", "symptom and guidance text for the Library page"],
], [0.38, 0.62]))
add(("p", "The server loads all models once at start-up and warms them up, so the first request is not slow. "
     "Requests are processed one at a time on the GPU behind a lock. A photograph takes about 1 to 3 seconds: "
     "the classifier and U-Net run on the Apple GPU and SAM 2 on the CPU. The process uses about 1 GB of "
     "memory, and no internet connection is needed during a demonstration."))
add(("h2", "4.6 Frontend"))
add(("p", "The frontend is a single-page React application with four pages ({fig:uihome}). *Diagnose* "
     "accepts an upload or a camera capture and shows the result card. *Journal* lists earlier scans with "
     "their confidence and lets the user correct a wrong label. *Library* describes the ten conditions. "
     "*The model* reads the latest metrics from the result files, so the numbers shown to users always match "
     "the experiments."))
add(("figrow", "uihome", [A + "ui/01_home.png", A + "ui/page_model.png"],
     "Leaf Ledger web app: upload page (left) and the model page that reports tested accuracy (right)"))
add(("h2", "4.7 Reproducibility"))
add(("ul", [
    "Fixed random seeds (42) for all splits; split membership is saved as JSON files in outputs/.",
    "Every model choice uses field-validation data only; test sets are scored once per final model.",
    "Training logs, per-epoch histories and all metrics are written to outputs/ and read directly by the "
    "report figures and by the web app.",
    "Exact package versions are pinned in requirements.txt.",
]))

# ---------------------------------------------------------------- CHAPTER 5
add(("h1", "Chapter 5: Result Analysis and Discussion"))
add(("h2", "5.1 Lab Accuracy"))
add(("p", "On the 3,632 held-out PlantVillage images, the final ensemble is correct on 99.2%. The MobileNetV2 "
     "baseline reached 93.5% after fine-tuning. Lab accuracy was never the difficulty; it is reported mainly "
     "to show that adapting to field data did not cost lab performance."))
add(("h2", "5.2 Field Accuracy: From 28% to 78%"))
add(("p", "{fig:progress} and {tab:board} trace the field accuracy through the project. Each step changed one "
     "thing, and each number is on the same leak-free test sets."))
add(("fig", "progress", A + "figs/field_progress_leaf.png",
     "Mean field test accuracy (bars) and lab accuracy (line) for each stage of the project", 0.95))
add(("table", "board", "Classifier results on the field test sets (accuracy, %)",
     ["Model", "Lab", "PlantDoc", "CCMT", "PlantSeg", "Field mean", "Gap (pts)"], [
    ["Baseline MobileNetV2 (lab only)", "93.5", "20.5", "34.6", "28.8", "28.0", "65.5"],
    ["E4: + PlantDoc + leaf images", "92.1", "40.7", "35.6", "42.4", "39.6", "52.6"],
    ["E5: + CCMT + PlantSeg, set loss", "90.9", "35.7", "60.7", "51.2", "49.2", "41.7"],
    ["S1: full unfreeze, balanced, TTA", "93.1", "50.2", "69.5", "67.2", "62.3", "30.8"],
    ["DINOv2-S", "98.6", "64.3", "81.7", "80.0", "75.3", "23.3"],
    ["ConvNeXt-T", "99.4", "63.1", "87.2", "76.0", "75.4", "24.0"],
    ["**Ensemble (final)**", "**99.2**", "**65.4**", "**87.4**", "**81.6**", "**78.1**", "**21.1**"],
], [0.34, 0.09, 0.11, 0.1, 0.11, 0.13, 0.12]))
add(("p", "Three steps did most of the work. Adding field images to training (E4, E5) gave the first 21 "
     "points. Training the whole network with domain-balanced batches (S1) added 13 more; with plain sampling "
     "the 14,528 PlantVillage images swamped the few hundred field images in every batch. Replacing MobileNetV2 "
     "with backbones pre-trained on much larger and more varied data added another 13. The ensemble of the two "
     "different architectures (a transformer and a CNN) then added about 3 points over either one alone, "
     "because they make different mistakes."))
add(("h2", "5.3 Results by Dataset and Class"))
add(("fig", "perds", A + "figs/per_dataset_leaf.png", "Accuracy per field dataset, baseline versus final ensemble", 0.62))
add(("p", "CCMT (87.4%) and PlantSeg (81.6%) are now close to useful accuracy ({fig:perds}). PlantDoc "
     "remains the hardest at 65.4%: its images are web photographs with several plants, text overlays, "
     "illustrations and very small leaves. Looking at the classes, healthy leaves (99% on CCMT), yellow leaf "
     "curl virus (85&ndash;100%) and late blight (79&ndash;100%) are recognised reliably. The weak classes are "
     "bacterial spot (46&ndash;59%) and mosaic virus (44&ndash;48%). Bacterial spot, early blight and Septoria "
     "all produce small dark spots and are confused with each other; mosaic virus shows only a subtle light and "
     "dark mottling. {fig:cm} shows the PlantDoc confusion matrix, where these confusions are visible."))
add(("fig", "cm", "../../outputs/cm_field_ens_dino16+cnx16_PlantDoc.png",
     "Confusion matrix of the final ensemble on the PlantDoc test set", 0.62))
add(("h2", "5.4 What Did Not Help"))
add(("p", "Three ideas were tested carefully and rejected, and we report them because they changed what we "
     "believe about the problem:"))
add(("ul", [
    "**Paste augmentation.** Cutting PlantVillage leaves out and pasting them onto field backgrounds gave "
    "75.5% versus 75.4% without it, which is within noise. The lab images are not the bottleneck.",
    "**Classifying SAM leaf crops.** Cropping individual leaves with SAM and classifying them lowered "
    "field-validation accuracy (74.8&ndash;80.7% versus 82.1% for the full image). SAM often picked a healthy "
    "leaf, a hand or the background, and nothing tells it which leaf is diseased.",
    "**Tuned ensemble weights.** Searching 66 weight combinations for three models on field validation found "
    "83.5% on validation but only 75.4% on test. With 591 validation images, tuning weights over-fits; equal "
    "weights are used instead.",
]))
add(("h2", "5.5 Lesion Segmentation"))
add(("table", "seg", "Lesion segmentation on 133 PlantSeg test photographs (micro-averaged, %)",
     ["Model", "Trained on", "Params", "Dice", "IoU", "Precision", "Recall"], [
    ["Colour rules", "no training", "&ndash;", "29.2", "17.1", "35.0", "25.1"],
    ["Pseudo-label U-Net", "800 PV leaves, pseudo-masks", "0.5 M", "26.9", "15.6", "29.0", "25.1"],
    ["Basic U-Net", "451 PlantSeg, human masks", "1.9 M", "58.3", "41.1", "56.1", "60.7"],
    ["ResNet34 U-Net", "451 PlantSeg, human masks", "24.4 M", "71.3", "55.4", "73.5", "69.2"],
    ["**ResNet34 U-Net + healthy (final)**", "+ 698 healthy photos", "24.4 M", "**71.5**", "**55.7**", "**73.9**", "**69.2**"],
], [0.27, 0.27, 0.09, 0.09, 0.09, 0.1, 0.09]))
add(("p", "Human masks made the largest difference ({tab:seg}, {fig:segbars}). The colour rules and the U-Net "
     "trained to imitate them both score below 30% Dice on field photographs, because in a field photo many "
     "things are brown or yellow that are not lesions: soil, stems, dead leaves, fruit. Training on human "
     "masks doubled the Dice score, and the pre-trained encoder added another 13 points. {fig:segqual} shows "
     "the difference: the colour rules light up the background, while the ResNet34 U-Net finds individual "
     "Septoria spots as well as large blight patches."))
add(("fig", "segbars", A + "figs/seg_bars_leaf.png", "Dice and IoU of the five segmentation approaches", 0.85))
add(("fig", "segqual", "../../outputs/task3_examples.png",
     "Lesion masks on PlantSeg test photographs: ground truth and the five methods", 1.0))
add(("h2", "5.6 Severity Estimation"))
add(("p", "On the 133 PlantSeg test photographs, predicted severity differs from the human-mask reference by "
     "16.2 percentage points on average (median 8.2), with a correlation of 0.55. The predicted class matches "
     "exactly in 59% of photographs and is within one class in 90% ({fig:sevfig}). Most errors are between "
     "neighbouring classes; the largest ones come from photographs with many overlapping leaves, where SAM's "
     "leaf outline and the human lesion boundary disagree."))
add(("figrow", "sevfig", [A + "figs/severity_scatter_leaf.png", A + "figs/severity_cm_leaf.png"],
     "Predicted versus reference severity (left) and severity-class agreement (right)"))
add(("table", "sev", "Severity evaluation summary", ["Check", "Data", "Result"], [
    ["Severity error vs human-mask reference", "PlantSeg test, 133 photos", "MAE 16.2 pts, median 8.2, r = 0.55"],
    ["Severity class within one", "PlantSeg test", "90% (exact 59%)"],
    ["Leaf mask quality (SAM 2)", "60 PlantVillage leaves with official masks", "IoU 85.2% (median 94.3%)"],
    ["Healthy leaves read as < 1%", "60 held-out PlantVillage healthy", "100%"],
    ["Healthy leaves read as < 1%", "159 field healthy (PlantDoc + CCMT)", "91% (93% below 10%)"],
], [0.36, 0.36, 0.28]))
add(("p", "Adding healthy photographs as empty masks fixed a real problem. Before the fix, healthy lab leaves "
     "were given a mean severity of 52.7%, because the U-Net had never seen a healthy leaf. After the fix, "
     "healthy lab leaves read 0.0% and 91% of field healthy leaves fall in class 0. The cost was a small "
     "increase in severity error on diseased photographs (MAE 14.5 to 16.2), which we accepted because "
     "telling a farmer that a healthy plant is half diseased is the worse mistake. {fig:sevqual} shows "
     "examples on field photographs."))
add(("fig", "sevqual", "../../outputs/task4_examples_plantseg.png",
     "Severity on PlantSeg test photographs: human lesion mask versus U-Net, both inside the SAM 2 leaf", 0.78))
add(("h2", "5.7 The Web Application in Use"))
add(("p", "{fig:uiresult} shows a complete result for a late-blight photograph from the held-out test set. "
     "The app reports 93% confidence and measures 11.4% of the leaf as diseased (moderate). Because late blight "
     "spreads quickly, the plan starts with “act today” and asks the grower to re-check in one day. "
     "The damage-map view ({fig:uimaps}) shows exactly what was measured, which lets the user judge whether to "
     "trust the number. For a healthy leaf the app reports 0% and no treatment; for a photograph with no leaf "
     "it refuses to give treatment advice."))
add(("fig", "uiresult", A + "ui/res_late_blight.png", "Result page for a late-blight test photograph", 0.78))
add(("figrow", "uimaps", [A + "ui/map_septoria_leaf_spot.png", A + "ui/map_early_blight.png"],
     "Damage maps: Septoria leaf spot, 65% severe (left) and early blight, 56.6% severe (right)"))
add(("figrow", "uisafe", [A + "ui/res_healthy.png", A + "ui/page_journal.png"],
     "A healthy leaf reported at 0% with no treatment (left) and the scan journal with corrections (right)"))
add(("h2", "5.8 Comparison with the Reference Papers"))
add(("table", "cmp", "Our results next to the reference papers", ["Task", "Reference papers", "This project", "Same-source test?"], [
    ["Lab classification", "96.7&ndash;99.4% (review [{cite:wang}])", "99.2%", "yes, both"],
    ["Field classification", "94.9% (Xiang [{cite:xiang}], same farm); 79&ndash;83% (field examples in [{cite:wang}])", "78.1% mean over 3 independent datasets", "papers mostly yes; ours no"],
    ["Lesion segmentation", "Dice 88.2&ndash;91.8% (Xiang, own data)", "Dice 71.5% on PlantSeg field photos", "theirs yes; ours separate dataset"],
    ["Severity", "qualitative examples (review)", "90% within one class of reference", "&ndash;"],
], [0.18, 0.36, 0.26, 0.2]))
add(("p", "The numbers are not directly comparable, and we think it is important to say why rather than "
     "claim to beat or trail the papers. Xiang et al. split one self-collected dataset at random, so test "
     "photographs share the camera, farm, lighting and background with training. We test on different "
     "datasets from those used for most of training, with near-duplicates removed, which is a harder setting. "
     "Under the same-source protocol our lab result matches the literature; under the cross-dataset protocol "
     "our field result sits in the range of the field studies quoted in the review {cite:wang}."))
add(("h2", "5.9 Discussion"))
add(("p", "The main lesson of the project is that the evaluation protocol decides what a number means. Our "
     "first field result looked like a 20-point improvement until we found duplicated photographs across the "
     "split. Once the protocol was fixed, every later decision could be trusted, including the negative "
     "results in Section 5.4."))
add(("p", "The second lesson is that data matched to the target matters more than model size. Field images in "
     "training, balanced sampling and human lesion masks each gave larger gains than any architecture "
     "change. The modern backbones helped most because their pre-training data is closer to real photographs "
     "than ImageNet alone."))
add(("p", "Finally, splitting severity into two masks made the system more trustworthy. Each part can be "
     "inspected in the damage map, and each was validated against its own reference: lesions against human "
     "masks, leaves against PlantVillage's official leaf masks."))
add(("h2", "5.10 Limitations"))
add(("ul", [
    "PlantDoc accuracy (65.4%) is still far from lab accuracy; small-spot diseases and mosaic virus remain weak.",
    "No smartphone photographs from local farms have been collected yet, so performance on Indian field "
    "conditions is untested.",
    "The severity reference uses SAM 2 leaves with human lesions, not human leaf outlines; true leaf-area "
    "ground truth on field photographs does not exist in these datasets.",
    "Some test sets are small (PlantSeg classification n = 125, several classes below 20 images), so "
    "per-class numbers are noisy.",
    "The models need about 1 GB of memory and a laptop-class processor; they do not yet run on a phone.",
]))

# ---------------------------------------------------------------- CONCLUSION
add(("h1", "Conclusion"))
add(("p", "This project set out to build a system that tells a tomato grower which disease is on a leaf and how "
     "much of the leaf it has taken, and to measure how well it works on real field photographs. All six "
     "core objectives were met."))
add(("p", "The disease classifier reaches 99.2% on lab images and 78.1% mean accuracy on three independent "
     "field datasets, up from 28.0% for the PlantVillage-only baseline; the lab-to-field gap shrank from 65.5 "
     "to 21.1 points. Lesion segmentation trained on human masks reaches 71.5% Dice on field photographs, more "
     "than twice the colour-threshold method. Combined with SAM 2 leaf masks, the system estimates severity "
     "within one class of the reference for 90% of field photographs and correctly reports healthy leaves as "
     "near 0%. Everything runs in a web application that explains its result, shows what it measured, refuses "
     "to advise on bad inputs and collects corrections."))
add(("p", "The results should be read as cross-dataset field results. They are lower than the 95%+ figures "
     "common in same-source studies, but they are a more honest estimate of what a grower would see, and the "
     "remaining errors are understood: cluttered web photographs and diseases with similar small spots."))

add(("h1", "Scope for Future Work"))
add(("ul", [
    "**Collect local field photographs.** The app already stores corrected scans in data/field_tomato/; a "
    "few hundred labelled phone photographs from nearby farms would test and improve real-world accuracy more "
    "than any model change.",
    "**Target the weak classes.** More field examples of bacterial spot and mosaic virus, and a lesion-aware "
    "classifier that looks at the segmented spots, could separate the small-spot diseases.",
    "**Human leaf outlines.** Annotating leaf boundaries on a small field set would give a true severity "
    "ground truth.",
    "**More crops.** Extend to potato and corn as planned in the project outline, reusing the same pipeline.",
    "**On-device inference.** Distil the ensemble into a mobile model and quantise the U-Net so that the app "
    "works offline on a phone.",
    "**Disease progression.** Use repeated scans of the same plant in the journal to track how severity "
    "changes over days.",
]))
