---
layout: post
title: "Paper Summary #12 - Image Recaptioning in DALL-E 3"
date: 2024-02-18 08:00:00
author: "Shreyansh Singh"
description: "The image recaptioning technique used in DALL-E 3 was extended to videos in Sora."
thumbnail: /assets/img/posts_images/dalle3_image_recaptioner/featured.png
tags: image-captioning generative-ai
categories: ["Computer Vision"]
giscus_comments: true
related_posts: false
permalink: "post/2024-02-18_dalle3_image_recaptioner/"
featured: false
toc:
  sidebar: left
---

{% include image.liquid url="/assets/img/posts_images/dalle3_image_recaptioner/featured.png" description="" %}

**Technical Paper**: [Improving Image Generation with Better Captions](https://cdn.openai.com/papers/dall-e-3.pdf)  

OpenAI's Sora is built upon the image captioning model which was described in quite some detail in the DALL-E 3 technical report.

-----

In general, in text-image datasets, the captions omit background details or common sense relationships, e.g. sink in a kitchen or stop signs along the road. They also omit the position and count of objects in the picture, color and size of the objects and any text present in the image.

OpenAI trained a captioner model to solve this.

An image captioner is similar to a language model that predicts the next token conditioned on the image and the past generated tokens. Since images are composed of many thousands of pixel values, conditioning on all of this information is very complex and inefficient. The solution DALL-E 3 used was to use CLIP's compressed representational space to condition upon. OpenAI jointly pre-trained a captioner with a CLIP and a language modeling objective using this formulation on the text and image pairs.

{% include image.liquid url="/assets/img/posts_images/dalle3_image_recaptioner/lm.png" description="" %}

However, this still doesn't solve the reluctance of the captioning model to provide details, as mentioned above. The fine-tuning of this captioner to be more descriptive and helpful for the text-to-image task is done in two phases.

First, they built a small dataset of captions that describe only the main subject of the image. The captioner is fine-tuned on this dataset. Now the model is more biased towards describing the main subject of the image.

Next, they created a dataset of long, highly-descriptive captions describing the contents of each image in the fine-tuning dataset. In addition to the main subject, these captions describe the surroundings, background, text found in the image, styles, coloration, etc. as well. The captioner is then fine-tuned on this dataset to generate descriptive synthetic captions.

{% include image.liquid url="/assets/img/posts_images/dalle3_image_recaptioner/synthetic_captions.png" description="Examples of alt-text accompanying selected images scraped from the internet, short synthetic captions (SSC), and descriptive synthetic captions (DSC)." %}

**There is a still a problem though...**

Text-to-Image diffusion models have a tendency to overfit to the text distribution. Using synthetic captions can lead to such issues since the captioner model can have many modal behaviours that won't be apparent but can bias the text-to-image model when trained on the synthetic captions.  
Examples of where this might occur is in letter casing, where punctuation appears in the caption (e.g. does it always end with a period?), how long the captions are, or stylistic tendencies such as starting all captions with the words "a" or "an".

OpenAI overcame this issue by regularizing the text inputs to a distribution that is similar to the humans. The ground-truth captions provide this already since they were drawn from a distribution of human-written text. The regularization can be introduced during training the model by randomly selecting either the ground truth or synthetic caption with a fixed percent chance. DALLE-3 used 95% synthetic captions and 5% ground truth captions.

{% include image.liquid url="/assets/img/posts_images/dalle3_image_recaptioner/perf.png" description="CLIP scores for text-to-image models trained on different caption types. Left is evaluation results with ground truth captions on our evaluation dataset. Right uses the descriptive synthetic captions from the same dataset" %}

{% include image.liquid url="/assets/img/posts_images/dalle3_image_recaptioner/synthetic_ratio.png" description="CLIP scores for text-to-image models trained on various blending ratios of descriptive synthetic captions and ground-truth captions. Evaluation performed using ground truth captions." %}

The above figure shows that using very high percentage of synthetic captions maximizes the performance of the models. But increasing the synthetic caption ratio implies biasing the model to the distribution of long, highly-descriptive captions emitted by the captioning model. OpenAI used GPT-4 to upsamples any caption into a highly descriptive one.

Here are some examples -

{% include image.liquid url="/assets/img/posts_images/dalle3_image_recaptioner/gpt_upsample.png" description="Effect of using 'upsampled' drawbench captions to create samples with DALL-E 3. Original drawbench captions on top, upsampled captions on bottom. Images are best of 4 for each caption." %}

Below is the prompt OpenAI used to "upsample" the captions.

{% include image.liquid url="/assets/img/posts_images/dalle3_image_recaptioner/upsample_prompt.png" description="" %}

<script data-name="BMC-Widget" data-cfasync="false" src="https://cdnjs.buymeacoffee.com/1.0.0/widget.prod.min.js" data-id="shreyanshsingh" data-description="Support me on Buy me a coffee!" data-message="" data-color="#FF5F5F" data-position="Right" data-x_margin="18" data-y_margin="18"></script>
