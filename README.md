### InversionNet Diffusion
```
Проект находится на стадии разработки.

Ссылка для скачивания датасета [1] https://openfwi-lanl.github.io/docs/data.html#vel
```

Разрабатывается генеративная модель для решения задачи полного обращения волновых полей. Для построения карт скоростей распространения сейсмических волн (акустическое приближение) используются две модели: автоэнкодер, предложенный в работе [1], применяемый для первичной обработки сейсмограмм, и диффузионная модель, предназначенная для повышения детализации и уточнения границ геологических пластов. Обучение моделей проводится на открытых синтетических данных, представленных в работе [2].


Перевода сейсмограммы в скоростой разрез пласта.
![](https://github.com/zozulyab/InversionNetDiffusion/raw/main/pics/Сейсмограмма.png)


#### Обучение модели

Обучение модели проводится с применением условной генерации. На вход подаются три составляющие:

1. Эмбеддинг шага генерации $t$;
2. Поле скоростей распространения волн, полученное с помощью InversionNet ($x_{\text{Inv}}$);
3. Зашумлённое целевое поле скоростей, которое рассчитывается по формуле  
   $x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\varepsilon$.

Здесь:
- $x_0$ — целевое поле скоростей;
- $\varepsilon \sim \mathcal{N}(0, I)$ — гауссов шум;
- $t$ — случайный шаг диффузии, выбираемый из равномерного распределения на интервале от 1 до 1000;
- $\bar{\alpha}_t$ — кумулятивный коэффициент шума, задаваемый с помощью косинусного планировщика.

Обучение модели заключается в минимизации квадрата отклонения между истинным шумом $\varepsilon$ и прогнозируемым шумом  
$\varepsilon_\theta(x_t, x_{\text{Inv}}, t)$, который вычисляется с использованием U-Net Denoising.  
Функция потерь имеет вид: $\mathcal{L} = \lVert \varepsilon - \varepsilon_\theta(x_t, x_{\text{Inv}}, t) \rVert^2$.


Архитектура сети.

![](https://github.com/zozulyab/InversionNetDiffusion/raw/main/pics/Архитектура.png)

Ошибка при обучении (InversionNet).

![](https://github.com/zozulyab/InversionNetDiffusion/raw/main/pics/InversionNet_loss.png)

Ошибка при обучении (Diffusion).

![](https://github.com/zozulyab/InversionNetDiffusion/raw/main/pics/Diffusion_loss.png)

Результат генерации.

![](https://github.com/zozulyab/InversionNetDiffusion/raw/main/pics/Result.png)

Оценка генерации с помощью MDSI [3] и MS-GMSD [4].

![](https://github.com/zozulyab/InversionNetDiffusion/raw/main/pics/Оценка_результатов.png)

#### Общие опции:
```
    -p,   --path                     Путь к корневой папке с обучающей выборкой (по умолчанию: dataset)
    -bt,  --batch_size_train         Размер батча для обучения (по умолчанию: 32)
    -bte, --batch_size_test          Размер батча для тестирования (по умолчанию: 8)
    -sht, --shuffle_train            Перемешивать данные при обучении (по умолчанию: True)
    -shv, --shuffle_test             Перемешивать данные при тестировании (по умолчанию: True)
    -shp, --shuffle_predict          Перемешивать данные при предсказании (по умолчанию: False)
    -nid, --name_inversion4diff      Имя обученной модели InversionNet для преобразования данных (по умолчанию: "")

    -l,   --lr                       Скорость обучения (learning rate) (для InversionNet: 1e-3, для диффузии: 1e-3)
    -e,   --epochs                   Количество эпох для обучения (для InversionNet: 31, для диффузии: 50)
    -sdr, --save_dir_logger          Директория для сохранения логов (по умолчанию: ML_flow_server)
    -sdc, --save_dir_checkpoints     Директория для сохранения чекпоинтов (по умолчанию: checkpoints)
    -drd, --default_root_dir         Корневая директория для сохранения (по умолчанию: ./)
    -es,  --epoch_save               Частота сохранения модели (в эпохах, по умолчанию: 1)
    -d,   --device                   Устройство для обучения (gpu/cpu, по умолчанию: gpu)
    -pr,  --precision                Точность вычислений (16 или 32, по умолчанию: 32)
    -rn,  --run_name                 Имя запуска (для InversionNet: "1", для диффузии: "2")
```
#### Опции для train_diffusion.py:
```
    -nns, --num_noise_steps          Количество шагов шума (по умолчанию: 1000)
    -bmin,--beta_min                 Минимальное значение бета (по умолчанию: 1e-4)
    -bmax,--beta_max                 Максимальное значение бета (по умолчанию: 0.999)
    -s,   --sf                       Коэффициент масштабирования (по умолчанию: 0.008)
    -is,  --img_save                  Сохранять изображения во время обучения (по умолчанию: True)
```
#### Опции для train_inversionnet.py:
```

    -g,   --gamma                    Коэффициент уменьшения скорости обучения (по умолчанию: 0.1)
    -se,  --scheduler_epoch          Эпоха, на которой уменьшается скорость обучения (по умолчанию: 15)

```

Скачать обученные модели возможно по ссылке: https://drive.google.com/file/d/1vo_mWPqmL_PyRstzzgpzoufHR-g8F8Tf/view?usp=sharing

Скачать сгенерированные 867 разрезов возможно по ссылке: https://drive.google.com/file/d/1QQDA-Rr_4uu0R2gfDCwlrmLbBfOEfjjN/view?usp=sharing

Источники:

[1] Deng C. et al. OpenFWI: Large-scale multi-structural benchmark datasets for full waveform inversion //Advances in Neural Information Processing Systems. – 2022. – Т. 35. – С. 6007-6020.

[2] Wu Y., Lin Y. InversionNet: An efficient and accurate data-driven full waveform inversion //IEEE Transactions on Computational Imaging. – 2019. – Т. 6. – С. 419-433.

[3] Nafchi H. Z. et al. Mean deviation similarity index: Efficient and  reliable full-reference image quality evaluator //Ieee Access. – 2016. –  Т. 4. – С. 5579-5590.

[4] Zhang B., Sander P. V., Bermak A. Gradient magnitude similarity  deviation on multiple scales for color image quality assessment //2017  IEEE International Conference on Acoustics, Speech and Signal Processing  (ICASSP). – IEEE, 2017. – С. 1253-1257.