# Error examples (app pipeline, fair-split test pairs)

Pair numbers match the `pair` column in `results/errors.csv`. Resume and job text are as they appear in the dataset.

## 1. Pair 347: Good Fit called No Fit

- Real label: **Good Fit**
- App's label: **No Fit**, score 29.9 / 100
- App's chances: No Fit 56%, Potential Fit 29%, Good Fit 16%
- Requirements found: 2 (0 strong, 0 partial, 2 missing)
- Skill words shared with the job: {'score': 0.0, 'found': [], 'missing': ['data warehouse', 'database', 'oracle', 'rdbms', 'relational database']}
- Length: resume 809 words, job 57 words

**What the app decided for each requirement**

| Requirement | Decision | Re-ranker score (0-1) | Best resume line it found |
|---|---|---|---|
| We are looking to get a Data ArchitectData analyst that has strong database data warehouse experience with multiple ... | missing | 0.00 | Created and managed dashboards on Tableau, Excel, and Premier. |
| The person need to have strong Oracle RDBMS and Microsoft SSISSSASSSRS background, with commanding organizational ... | missing | 0.00 | Guided employees in handling difficult or complex problems. |

**Job description**

```
Job Title: Data architectData analyst Location: Juno Beach, FLJob description:We are looking to get a Data ArchitectData analyst that has strong database data warehouse experience with multiple services including relational database (designdevelopment), integration services, analysis services and reporting services.The person need to have strong Oracle RDBMS and Microsoft SSISSSASSSRS background, with commanding organizational skills including crisp communication.
```

**Resume (first 1,200 characters)**

```
SummaryDedi100 Montgomery St. 10th Floorted Health 100 Montgomery St. 10th Floorre Administrator at improving team productivity, policies, clini100 Montgomery St. 10th Floorl processes, and performance improvement to maintain sustainability, and lowering Readmissions, Length of Stay, and Adverse Events. Patient- Centered focus on all administrative, clini100 Montgomery St. 10th Floorl, and data- driven proficiencies. Helpful, positive, and effective team builder and participant. SkillsInformation System StrategyPatient 100 Montgomery St. 10th Floorre InitiativesQuality ImprovementWorkflow EfficiencyClini100 Montgomery St. 10th Floorl ProcessLean PerformanceSurvey Readiness and PreparednessDashboard ManagementProblem ResolutionContractsPolicies, Procedures, and ComplianceSupervision & LeadershipRelationship BuildingPlanning & OrganizingMicrosoft OfficeData ManagementTeam Management ExperienceClini100 Montgomery St. 10th Floorl Data Analyst,01/2022toCurrentNorthwell Health–Port Jefferson,NY,Collected, recorded and analyzed performance data and metrics related to reimbursement for Residents, Intensivists, and Hospitalists.Worked closely with the Director of Quality, Infection ...
```

## 2. Pair 159: No Fit called Good Fit

- Real label: **No Fit**
- App's label: **Good Fit**, score 91.2 / 100
- App's chances: No Fit 7%, Potential Fit 4%, Good Fit 89%
- Requirements found: 1 (1 strong, 0 partial, 0 missing)
- Skill words shared with the job: {'score': 1.0, 'found': ['bootstrap', 'css', 'html', 'java', 'javascript', 'jquery', 'json', 'xml'], 'missing': []}
- Length: resume 714 words, job 33 words

**What the app decided for each requirement**

| Requirement | Decision | Re-ranker score (0-1) | Best resume line it found |
|---|---|---|---|
| Role: Java Developer Duration: 12 months Required Skills Developed web application using Java, J2EE, HTML, CSS, ... | covered | 0.59 | Environment: Unix, Java, Python, Ansible, Splunk, Pod Architecture, Tomcat, Maven, Git, Jenkins, SQL.Java Developer - ... |

**Job description**

```
Role: Java Developer Duration: 12 months Required Skills Developed web application using Java, J2EE, HTML, CSS, JavaScript, jQuery, JSON, XML, JavaScript Framework, Bootstrap 3 or 4, Angular, JSP (Java Server Pages)Angular Framework, AJAX
```

**Resume (first 1,200 characters)**

```
Summary7 years of industry experience developing back-end of large-scale, enterprise applications at fortune companies.Work as a member of a team, helping the team respond quickly and effectively to business needs.Experienced working in fast-paced, Agile and Continuous Integration environments.Strong design, coding, debugging and testing skills using Core Java and J2EE.Solid understanding of algorithms, data structures, object-oriented design, and multi-threading.Hands-on backend experience building RESTful services using Jersey framework.Experience with Spring Framework using Core Spring, Spring Boot, MVC, and Security.Cloud experience using AWS Java SDK, EC2, and S3.Experience with relational and NoSQL datababases using PostgreSQL, Oracle and Couchbase.Hands-on experience with scripting languages including Python, and Unix Bash.DevOps experience using Jenkins, Linux, Maven, GitHub, and Docker. ExperienceSoftware Engineer,06/2017toCurrentGaf Buildings Materials Corp. Of America–Hartford,CT,Work as contractor at Apple through Infosys. Develop IT automation solution that enables Continuous Integration and Continuous Delivery (CI/CD) model for automatic application deployments at ...
```

## 3. Pair 225: Potential Fit called No Fit

- Real label: **Potential Fit**
- App's label: **No Fit**, score 30.8 / 100
- App's chances: No Fit 58%, Potential Fit 22%, Good Fit 20%
- Requirements found: 6 (0 strong, 0 partial, 6 missing)
- Skill words shared with the job: {'score': 0.0, 'found': [], 'missing': ['aws cloud', 'big data', 'business intelligence', 'data engineering', 'data modeling', 'data storage', 'data transformation', 'data warehouse', 'databases', 'modeling', 'nosql', 'pipelines', 'programming', 'python', 'sql']}
- Length: resume 309 words, job 135 words

**What the app decided for each requirement**

| Requirement | Decision | Re-ranker score (0-1) | Best resume line it found |
|---|---|---|---|
| Role: Lead Data EngineerLocation: RemoteDuration: Long Term 8 to 10 years of experience working in data engineering, ... | missing | 0.00 | Creating canned and custom reports via Data Reporting Services with the assistance of the Director of Data Analytics for the purpose of analyzing all aspects ... |
| Ideal candidate will have the following skills: A successful history of manipulating, processing and extracting value ... | missing | 0.00 | Skillsclient, clients, customer service, documentation, equity, fixed income, leadership, team-building, Director, marketing, Microsoft Excel, Outlook, Power ... |
| Expertise in data modeling, data access and data storage techniques. | missing | 0.00 | Creating canned and custom reports via Data Reporting Services with the assistance of the Director of Data Analytics for the purpose of analyzing all aspects ... |
| The candidate should have foundational knowledge of dimensional modeling to build a data warehouse Strong experience ... | missing | 0.00 | Creating canned and custom reports via Data Reporting Services with the assistance of the Director of Data Analytics for the purpose of analyzing all aspects ... |
| Skills using DBT framework for data transformation is plus Robust programming skills and strong experience with Python ... | missing | 0.00 | Skillsclient, clients, customer service, documentation, equity, fixed income, leadership, team-building, Director, marketing, Microsoft Excel, Outlook, Power ... |
| Experience with AWS cloud services: EC2, EMR, RDS, Redshift | missing | 0.00 | Assisted in car reservations and developed great customer service. |

**Job description**

```
Role: Lead Data EngineerLocation: RemoteDuration: Long Term 8 to 10 years of experience working in data engineering, business intelligence or related field delivering large scale data platforms and services. Ideal candidate will have the following skills: A successful history of manipulating, processing and extracting value from large, disconnected datasets. Expertise in data modeling, data access and data storage techniques. The candidate should have foundational knowledge of dimensional modeling to build a data warehouse Strong experience building transformational logic using SQL on relational SQL and NoSQL databases. Skills using DBT framework for data transformation is plus Robust programming skills and strong experience with Python to ingest, transform and load the data Experience building and optimizing big data data pipelines, architectures and data sets using tools like Airflow. Experience with AWS cloud services: EC2, EMR, RDS, Redshift
```

**Resume (first 1,200 characters)**

```
Summarytyee HighlightsMicrosoft Excel, Word, Outlook, Power Point, FileZilla, QuickCap ExperienceData Analyst,09/2015-06/2016Altice Usa–Tyler,TX,Loading daily, weekly, or monthly enrollment files into QuickCap and performing a reconciliation on members added / subtracted vs.the previous file.Performing a monthly reconciliation on enrollment files vs.capitation payments.Performing a monthly reconciliation of per member, per month utilization and costs by client.Creating canned and custom reports via Data Reporting Services with the assistance of the Director of Data Analytics for the purpose of analyzing all aspects of business performance.Security Analyst,09/2014-01/1Cisco Systems, Inc.–Minneapolis-St. Paul,MN,Allocated billions in trades by end of the day Monitor an average of 200 trade breaks daily with a 60-70% settlement rate at end of day Traded confirmation and allocation to client sub accounts Ensure accuracy and timeliness of real time customer trade confirmations to clients Allocated, monitored, and settled across all global markets for equity and fixed income trades Manages exceptions relating to sub-allocated trades Created and analyzed report dashboards and metrics for ...
```
