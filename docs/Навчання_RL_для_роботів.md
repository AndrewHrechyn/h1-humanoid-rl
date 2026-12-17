# Як навчитися тренувати роботів через Reinforcement Learning

Персональний гайд: від нуля до тренування гуманоїдів в Isaac Lab.
Прив'язаний до твого встановлення: `C:\isaac\IsaacLab`, Python-середовище `C:\isaac\env_isaaclab`, GPU RTX 5070 Ti Laptop (12 ГБ).

---

## 0. Що ти щойно зробив (розбір на пальцях)

Ти запустив тренування **Unitree H1** (гуманоїд) у задачі `Isaac-Velocity-Flat-H1`:

- **Середовище (environment)** — симуляція: робот на рівній підлозі. Йому дають *команду швидкості* (наприклад, "йди вперед 0.8 м/с і повертай вліво"), і він має її виконати, не впавши.
- **Агент / політика (policy)** — нейромережа. На вході *спостереження* (швидкість корпусу, гравітація в системі корпусу, положення і швидкості суглобів, попередня дія, команда). На виході *дії* (цільові кути суглобів, які далі відпрацьовує PD-регулятор).
- **Нагорода (reward)** — число, яке симуляція видає на кожному кроці: "+" за виконання команди швидкості, "−" за падіння, ривки, ковзання ніг тощо.
- **Алгоритм PPO** (бібліотека `rsl_rl`) підкручує ваги мережі так, щоб сумарна нагорода росла.
- **Паралельні середовища (`--num_envs`)** — тисячі копій робота одночасно на GPU. Це не "батч" напряму. Батч однієї ітерації = `num_envs × num_steps_per_env` = 4096 × 24 ≈ 98 тис. переходів.

Порівняння двох запусків:

| Запуск | Роботів | Ітерацій | Тривалість епізоду наприкінці | Нагорода |
|---|---|---|---|---|
| 1 | 64 | 500 | ~64 кроки (падає за 1–2 с) | −4.9 |
| 2 | 4096 | 500 | ~966 кроків (майже не падає) | +27 (на середині) |

**Головний урок:** у RL для роботів важливий загальний обсяг досвіду. Масовий паралелізм на GPU — причина, чому сьогодні робота можна навчити ходити за 10 хвилин, а не за тиждень.

---

## 1. Дорожня карта (у якому порядку вчити)

```
Етап 1  Python + NumPy + основи PyTorch               (2–4 тижні)
Етап 2  Математика: лінал, ймовірності, градієнти      (паралельно, по ходу)
Етап 3  Основи ML і нейромереж                         (2–4 тижні)
Етап 4  Теорія RL: MDP, value, policy gradient, PPO    (4–6 тижнів)
Етап 5  Практика RL на простих задачах (Gymnasium)     (2–4 тижні)
Етап 6  Фізична симуляція: MuJoCo, Isaac Lab           (2–4 тижні)
Етап 7  Локомоція: reward shaping, domain rand., curriculum
Етап 8  Свої задачі / свої роботи / sim-to-real
```

Не треба вчити все ідеально перед практикою. Найкраще працює так: трохи теорії → одразу запуск → ламаєш параметри → дивишся, що змінилось.

---

## 2. Курси та матеріали

### 2.1 Основи (якщо Python/ML ще слабкі)
- **Andrej Karpathy — "Neural Networks: Zero to Hero"** (YouTube, безкоштовно). Будуєш нейромережі з нуля, після цього розумієш backprop "руками".
- **3Blue1Brown — серії "Neural Networks" та "Essence of Linear Algebra"** (YouTube). Інтуїція з картинками.
- **"Dive into Deep Learning"** — d2l.ai, безкоштовна інтерактивна книга з кодом на PyTorch.
- **fast.ai — Practical Deep Learning for Coders**. Практичний підхід "спочатку роби, потім розбирайся".
- Офіційні туторіали **PyTorch** (pytorch.org/tutorials).

### 2.2 Reinforcement Learning — теорія
- **Hugging Face Deep RL Course** — huggingface.co/learn/deep-rl-course
  ⭐ Найкращий старт: безкоштовно, з практикою, від Q-learning до PPO. **Почни з нього.**
- **OpenAI Spinning Up in Deep RL** — spinningup.openai.com
  Короткий і чіткий вступ до policy gradient, PPO, SAC з кодом. Обов'язково прочитай розділи "Key Concepts" та "Intro to Policy Optimization".
- **David Silver — RL Course (UCL / DeepMind)** (YouTube, 10 лекцій). Класика теорії: MDP, динамічне програмування, TD-learning.
- **Sutton & Barto — "Reinforcement Learning: An Introduction" (2nd ed.)** — безкоштовна книга на сайті авторів (incompleteideas.net). "Біблія" RL; читай вибірково, розділи 1–6 і 13.
- **UC Berkeley CS285 — Deep Reinforcement Learning (Sergey Levine)**. Лекції на YouTube, сайт курсу rail.eecs.berkeley.edu/deeprlcourse. Глибокий університетський рівень; дуже релевантний для робототехніки.
- **Stanford CS234 (Emma Brunskill)** — альтернатива CS285, теж на YouTube.

### 2.3 Робототехніка та симуляція
- **Isaac Lab Documentation** — isaac-sim.github.io/IsaacLab
  Розділи: Getting Started → Tutorials (створення сцени, менеджер-based середовища, власні нагороди) → Available Environments.
- **NVIDIA Deep Learning Institute (DLI)** — безкоштовні та платні курси з Isaac Sim / робототехніки (шукай "Isaac Sim" на сайті NVIDIA DLI).
- **MuJoCo** (mujoco.org) + **MuJoCo Playground** від Google DeepMind. Легша альтернатива для експериментів; добре для розуміння фізики.
- **Modern Robotics (Kevin Lynch, Northwestern)** — курс на Coursera + безкоштовна книга. Кінематика, динаміка, керування: те, що "під капотом" у робота.
- **Underactuated Robotics (Russ Tedrake, MIT)** — безкоштовний онлайн-підручник і лекції. Класична теорія ходьби та балансу.

### 2.4 Ключові статті (читати після основ RL)
| Стаття | Чому важлива |
|---|---|
| Schulman et al., 2017 — *Proximal Policy Optimization Algorithms* | Алгоритм, яким ти тренуєш |
| Schulman et al., 2015 — *High-Dimensional Continuous Control Using GAE* | Звідки `lam=0.95` (GAE) |
| Rudin et al., 2021 — *Learning to Walk in Minutes Using Massively Parallel Deep RL* | Основа `rsl_rl` / `legged_gym`; саме цей підхід ти запускав |
| Hwangbo et al., 2019 — *Learning Agile and Dynamic Motor Skills for Legged Robots* | Класика sim-to-real (ANYmal) |
| Peng et al., 2018 — *DeepMimic* | Навчання рухів з motion capture |
| Peng et al., 2021 — *AMP: Adversarial Motion Priors* | Природна хода без ручного reward shaping |
| Radosavovic et al., 2023/2024 — *Real-World Humanoid Locomotion with RL* | Гуманоїд, навчений у симуляції, ходить у реальному світі |
| Tobin et al., 2017 — *Domain Randomization* | Чому рандомізуємо фізику в симуляції |

### 2.5 Репозиторії, які корисно читати
- `isaac-sim/IsaacLab` — те, що в тебе встановлено.
- `leggedrobotics/rsl_rl` — PPO, яким ти тренуєш. Код короткий, **прочитай його повністю**, це дуже корисно.
- `leggedrobotics/legged_gym` — попередник Isaac Lab для локомоції; багато туторіалів в інтернеті базуються на ньому.
- `unitreerobotics/unitree_rl_gym` — тренування роботів Unitree (Go2, H1, G1) + деплой на реального робота.
- `roboterax/humanoid-gym` — гуманоїди + sim-to-sim перевірка в MuJoCo.
- `vwxyzjn/cleanrl` — однофайлові реалізації RL-алгоритмів (PPO в ~300 рядках). Ідеально для розуміння.

---

## 3. Теорія RL — мінімум, який треба розуміти

### 3.1 MDP (Markov Decision Process)
- **Стан** `s`, **дія** `a`, **нагорода** `r`, **перехід** `s → s'`.
- **Політика** `π(a|s)` — ймовірність дії в стані.
- **Повернення (return)** `G = r₀ + γ·r₁ + γ²·r₂ + ...`, де `γ` (gamma, у тебе 0.99) — наскільки агент цінує майбутнє.
- **Функція цінності** `V(s)` — очікуване повернення зі стану `s`.
- **Advantage** `A(s,a) = Q(s,a) − V(s)` — наскільки дія краща за "середню".

### 3.2 Policy Gradient → PPO
1. Збираємо досвід поточною політикою (rollout).
2. Рахуємо advantage (через GAE: `gamma`, `lam`).
3. Збільшуємо ймовірність дій з позитивним advantage, зменшуємо з негативним.
4. **PPO** обмежує, наскільки сильно політика може змінитися за раз (`clip_param=0.2`), щоб навчання не "вибухало".

**Actor-Critic:** у PPO дві мережі.
- **Actor** — політика (видає дії).
- **Critic** — оцінює `V(s)` для розрахунку advantage.

### 3.3 On-policy vs Off-policy
- **On-policy (PPO):** вчиться тільки на свіжих даних поточної політики. Простий, стабільний, ідеально масштабується з тисячами паралельних середовищ. Стандарт для локомоції.
- **Off-policy (SAC, TD3):** перевикористовує старі дані з replay buffer. Ефективніший за кількістю зразків, але гірше масштабується на GPU-паралелізм.

---

## 4. Гіперпараметри твого H1 (файл `rsl_rl_ppo_cfg.py`)

Шлях: `C:\isaac\IsaacLab\source\isaaclab_tasks\isaaclab_tasks\core\velocity\config\h1\agents\rsl_rl_ppo_cfg.py`

| Параметр | Значення | Що означає |
|---|---|---|
| `num_steps_per_env` | 24 | Скільки кроків кожен робот робить за одну ітерацію збору даних |
| `max_iterations` | 500 (flat) / 2000 (rough) | Кількість ітерацій навчання |
| `save_interval` | 50 | Чекпоінт кожні 50 ітерацій |
| `hidden_dims` | [128,128,128] (flat), [512,256,128] (rough) | Розмір мережі |
| `activation` | elu | Функція активації |
| `init_std` | 1.0 | Початковий "шум" дій (exploration) |
| `clip_param` | 0.2 | PPO clipping |
| `entropy_coef` | 0.01 | Бонус за різноманітність дій (exploration) |
| `num_learning_epochs` | 5 | Скільки разів проходимо по батчу |
| `num_mini_batches` | 4 | На скільки частин ділимо батч |
| `learning_rate` | 1e-3 | Швидкість навчання |
| `schedule` | adaptive | LR підлаштовується, щоб KL ≈ `desired_kl` |
| `desired_kl` | 0.01 | Цільова "відстань" між старою і новою політикою |
| `gamma` | 0.99 | Дисконт майбутніх нагород |
| `lam` | 0.95 | GAE λ (баланс bias/variance для advantage) |
| `max_grad_norm` | 1.0 | Обрізання градієнтів |

---

## 5. Reward shaping — серце локомоції

Нагороди H1 у flat-версії (`flat_env_cfg.py` поверх `rough_env_cfg.py`; фактичні значення є в `checkpoints/*/params/env.yaml`):

| Терм | Вага | Навіщо |
|---|---|---|
| `track_lin_vel_xy_exp` | +1.0 | Виконувати команду лінійної швидкості |
| `track_ang_vel_z_exp` | +1.0 | Виконувати команду повороту |
| `feet_air_time` | +1.0 (поріг 0.6 с) | Заохочує піднімати ноги (крокувати, а не шаркати). У rough-версії вага 0.25 |
| `air_time_variance` | −2.0 | Однаковий ритм лівої і правої ноги (без кульгання); тільки у flat-версії |
| `ang_vel_xy_l2` | −0.05 | Не розгойдуватись |
| `termination_penalty` | −200 | Великий штраф за падіння |
| `feet_slide` | −0.25 | Штраф за ковзання стоп по підлозі |
| `dof_pos_limits` (щиколотки) | −1.0 | Не впиратися в межі суглобів |
| `joint_deviation_hip/arms/torso` | −0.2 / −0.2 / −0.1 | Тримати "неважливі" суглоби біля нейтральної пози |
| `flat_orientation_l2` | −1.0 | Тримати корпус рівно |
| `action_rate_l2` | −0.005 | Плавні дії, без ривків |
| `dof_acc_l2` | −1.25e-7 | Штраф за великі прискорення суглобів |

**Правила reward shaping:**
1. Починай з мінімуму: "виконуй команду" + "не падай". Додавай штрафи по одному.
2. Агент **завжди** знайде лазівку (reward hacking): стрибає на одній нозі, повзе, вібрує. Дивись на робота очима (play), а не тільки на графіки.
3. Штрафи на плавність (`action_rate`, `dof_acc`) критичні для реального робота: без них мотори "дзижчать".
4. Логи по кожному терму є в TensorBoard (`Episode_Reward/...`), дивись, який терм домінує.

---

## 6. Практика в Isaac Lab (твої команди)

Перед запуском (PowerShell):
```powershell
$env:OMNI_KIT_ACCEPT_EULA = "YES"
cd C:\isaac\IsaacLab
$py = "C:\isaac\env_isaaclab\Scripts\python.exe"
```

**Тренування без вікна (швидко):**
```powershell
& $py scripts\reinforcement_learning\train.py --rl_library rsl_rl --task Isaac-Velocity-Flat-H1 --num_envs 4096 --max_iterations 500
```

**Тренування з вікном (повільніше, для малої кількості роботів):**
```powershell
& $py scripts\reinforcement_learning\train.py --rl_library rsl_rl --task Isaac-Velocity-Flat-H1 --num_envs 64 --visualizer newton_gl
```

**Play / інференс (бере останній чекпоінт):**
```powershell
& $py scripts\reinforcement_learning\play.py --rl_library rsl_rl --task Isaac-Velocity-Flat-H1 --num_envs 16 --visualizer newton_gl
```

**Продовжити тренування / конкретний чекпоінт:** аргументи `--checkpoint`, `--run_name`, `--experiment_name` (див. `train.py --rl_library rsl_rl --help`).

**Логи і чекпоінти:** `C:\isaac\IsaacLab\logs\rsl_rl\h1_flat\<дата_час>\` (файли `model_XXX.pt`).

**TensorBoard (графіки навчання):**
```powershell
& C:\isaac\env_isaaclab\Scripts\python.exe -m tensorboard.main --logdir C:\isaac\IsaacLab\logs\rsl_rl
```
Потім відкрий http://localhost:6006

### Інші доступні гуманоїдні задачі
- `Isaac-Velocity-Rough-H1`: H1 на нерівному рельєфі (довше: 2000 ітерацій, більша мережа)
- `Isaac-Velocity-Flat-G1` / `Isaac-Velocity-Rough-G1`: Unitree G1 (більше суглобів, складніше)
- `Isaac-Humanoid` / `Isaac-Humanoid-Direct`: класичний "MuJoCo-гуманоїд", біжить уперед

### Як читати метрики в консолі
- **Mean reward** має рости. Від'ємна на початку — це нормально.
- **Mean episode length** — скільки кроків робот протримався. Максимум ≈ 1000 (20 с). Близько до максимуму = не падає.
- **Episode_Reward/track_lin_vel_xy_exp** показує, наскільки добре виконує команду.
- **Mean action noise std** зменшується з часом: політика стає впевненішою.
- **Iteration time** показує швидкість. Без візуалізації в рази швидше на великій кількості роботів.

---

## 7. Вправи (від простих до складних)

1. **Масштабування:** натренуй H1 Flat з `--num_envs` 256, 1024, 4096 (по 500 ітерацій). Порівняй криві в TensorBoard. Висновок про sample efficiency.
2. **Мережа:** зміни `hidden_dims` на `[64,64]` і `[512,256,128]`. Що змінилось?
3. **Reward hacking:** обнули `feet_air_time` і `feet_slide`. Подивись у play, як змінилася хода.
4. **Плавність:** поставь `action_rate_l2 = 0`. Подивись на "тремтіння".
5. **Команди:** у `rough_env_cfg.py` дозволь бічний рух: `lin_vel_y = (-0.5, 0.5)`.
6. **Rough terrain:** натренуй `Isaac-Velocity-Rough-H1` (2000 ітерацій, ~4096 роботів).
7. **G1:** перенеси досвід на `Isaac-Velocity-Flat-G1`.
8. **Свій терм нагороди:** напиши функцію в `mdp/rewards.py`, наприклад, нагороду за підняті руки або за певну висоту кроку.
9. **Своє середовище:** пройди туторіали Isaac Lab "Creating a Manager-Based RL Environment".
10. **Sim-to-sim:** експортуй політику (play зазвичай зберігає `exported/policy.pt`/`.onnx`) і спробуй запустити в MuJoCo (див. humanoid-gym).

---

## 8. Шлях до реального робота (sim-to-real)

Поняття, які треба знати:
- **Reality gap** — симуляція ≠ реальність (тертя, затримки, неточна маса, люфти).
- **Domain randomization** — рандомізуємо масу, тертя, поштовхи (`events` у конфігу: `add_base_mass`, `base_external_force_torque`, `push_robot`). Політика стає стійкою.
- **Actuator network / моделі приводів** — точніша модель моторів.
- **Шум спостережень** — додаємо шум до сенсорів у симуляції.
- **Затримки (latency)** — моделюємо затримку керування.
- **Asymmetric actor-critic** — critic бачить "привілейовану" інформацію (точну швидкість, тертя), actor тільки реальні сенсори.
- **Teacher-student** — вчитель тренується з повною інформацією, учень (distillation) тільки з тим, що є на реальному роботі.
- **Sim-to-sim перевірка** — перед реальним роботом проганяють політику в іншому симуляторі (MuJoCo), щоб перевірити стійкість.

---

## 9. Глосарій

| Термін | Пояснення |
|---|---|
| Environment / env | Одна копія симуляції з роботом |
| Episode | Одна "спроба" від ресету до падіння або таймауту |
| Rollout | Збір досвіду поточною політикою |
| Observation | Те, що бачить політика |
| Action | Те, що видає політика (тут: цільові кути суглобів) |
| Policy / Actor | Мережа, яка обирає дії |
| Critic / Value function | Мережа, що оцінює "наскільки добрий стан" |
| Advantage | Наскільки дія краща за очікувану |
| GAE | Спосіб рахувати advantage (параметр λ) |
| PPO | Proximal Policy Optimization, основний алгоритм |
| KL divergence | Міра відмінності між старою і новою політикою |
| Entropy | Міра випадковості політики (exploration) |
| Checkpoint | Збережені ваги мережі |
| Inference / play | Запуск натренованої політики без навчання |
| Headless | Без вікна візуалізації |
| Curriculum | Поступове ускладнення задачі (наприклад, рельєфу) |
| PD-контролер | Перетворює цільовий кут суглоба на момент мотора |
| Decimation | Скільки кроків фізики на один крок політики |

---

## 10. План на перші 2 тижні (конкретно)

**Тиждень 1**
- [ ] Hugging Face Deep RL Course, юніти 1–3 (концепції + Q-learning)
- [ ] Spinning Up: "Key Concepts in RL" і "Intro to Policy Optimization"
- [ ] Запусти `Isaac-Velocity-Flat-H1` на 4096 роботах, відкрий TensorBoard, розберись з кожною метрикою
- [ ] Прочитай `rough_env_cfg.py` і `velocity_env_cfg.py` повністю

**Тиждень 2**
- [ ] HF Deep RL Course, юніт про PPO
- [ ] Прочитай статтю про PPO і "Learning to Walk in Minutes"
- [ ] Прочитай код PPO в `rsl_rl` (пакет `rsl_rl` у `C:\isaac\env_isaaclab\Lib\site-packages\rsl_rl`)
- [ ] Зроби вправи 1–4 з розділу 7

Після цього ти вже розумітимеш 80% того, що відбувається в тренуванні локомоції.

---

## 11. Спільноти
- **Isaac Lab GitHub Discussions / Issues**: питання по фреймворку
- **NVIDIA Developer Forums** (розділ Isaac Sim)
- **r/reinforcementlearning** і **r/robotics** на Reddit
- Discord-сервер Hugging Face (канал з RL)

Успіхів! 🤖
