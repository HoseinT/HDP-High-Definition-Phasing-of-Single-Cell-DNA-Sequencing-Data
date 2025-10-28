import pandas as pd
import concurrent.futures
import plotly_express as px

def process_chrom_region(args):
    chrom, region = args  # Unpack tuple argument
    columns = 'Chromosome POS ID REF ALT Score FILTER INFO FORMAT Sample'.split()
    
    try:
        shp = pd.read_csv(f'10X_scBC/1.hpt/breast_tissue_A_2k_possorted_bam/{chrom}/{chrom}.shapeit.vcf.gz', sep='\t', comment='#', header=None)
        tst = pd.read_csv(f'10X_scBC/2.count/breast_tissue_{region}_2k_possorted_bam/{chrom}.htag.count.txt.gz', sep='\t', header=None)
        whp = pd.read_csv(f'10X_scBC/1.hpt/breast_tissue_A_2k_possorted_bam/{chrom}/{chrom}.wtsp.Manul.vcf.gz', sep='\t', comment='#', header=None)
    except FileNotFoundError:
        print(f"Skipping missing files for Chromosome {chrom}, Region {region}")
        return
    
    whp = whp.rename(columns={i: x for i, x in enumerate(columns)})
    shp = shp.rename(columns={i: x for i, x in enumerate(columns)})

    # Process shapeit VCF
    shpt = shp.loc[:, 'Chromosome POS REF ALT Sample'.split()].rename(columns={'Sample': 'ShapeitGT'})

    # Process whatshap VCF
    whp = whp.assign(whatshpGT=[x.split(':')[0] for x in whp.Sample])
    whp = whp.assign(Chromosome=whp.Chromosome.astype(str))
    shpt = shpt.assign(Chromosome=[str(x[3:]) for x in shp.Chromosome])
    whp = whp.assign(PS=[x.split(':')[-1] for x in whp.Sample])

    # Merge data
    shpm = shpt.merge(whp.loc[:, 'Chromosome POS REF ALT whatshpGT PS'.split()], on='Chromosome POS REF ALT'.split())
    shpm = shpm.assign(swapped_by_shapeit=shpm.ShapeitGT == shpm.whatshpGT)

    # Identify strange PS values
    tmp = shpm.groupby('PS').agg({'swapped_by_shapeit': 'nunique'})['swapped_by_shapeit']
    strange_PS = set(tmp[tmp == 2].index)
    tst = tst.rename(columns={i: x for i, x in enumerate('cell Chromosome PS allele bin_number counts'.split())})
    PS_dict = shpm.loc[:, 'PS swapped_by_shapeit'.split()].set_index('PS').to_dict()['swapped_by_shapeit']
    tst = tst.assign(PS=tst.PS.astype(str))
    tstt = tst[tst.PS.isin(PS_dict)]
    tstt = tstt.assign(shapeit_allele=[2 - x.allele if PS_dict[x.PS] else x.allele - 1 for i, x in tstt.iterrows()])
    tstt = tstt.groupby('cell Chromosome PS allele bin_number shapeit_allele'.split()).agg({'counts': 'sum'}).reset_index()
    tstt = tstt.pivot(index='cell Chromosome PS allele bin_number'.split(), columns='shapeit_allele', values='counts').fillna(0).reset_index()
    tstt = tstt.assign(bin_number=tst.Chromosome.astype(str) + '-' + tstt.bin_number.astype(str))
    tstt.to_csv(f'counts/{region}-{chrom}.counts.tsv', sep='\t', index=False)

    # Second file processing
    try:
        tst = pd.read_csv(f'10X_scBC/2.count/breast_tissue_{region}_2k_possorted_bam/{chrom}.all.count.txt.gz', sep='\t', header=None)
        tst = tst.rename(columns={i: x for i, x in enumerate('cell Chromosome bin_number counts'.split())})
        tst = tst.groupby('cell Chromosome bin_number'.split()).agg({'counts': 'sum'}).reset_index()
        tst = tst.assign(bin_number=tst.Chromosome.astype(str) + '-' + tst.bin_number.astype(str))
        tst.to_csv(f'counts-all/{region}-{chrom}.counts.tsv', sep='\t', index=False)
    except FileNotFoundError:
        print(f"Skipping missing count file for {region}-{chrom}")

if __name__ == "__main__":
    #chromosomes = list(range(1, 23)) + ['X']
    chromosomes = list(range(10, 20))
    #regions = 'A B C D E'.split()
    regions = 'A'.split()
    tasks = [(chrom, region) for chrom in chromosomes for region in regions]

    # Use multiprocessing for better performance
    with concurrent.futures.ProcessPoolExecutor(max_workers=20) as executor:
        executor.map(process_chrom_region, tasks)



def process_region_DLP(shapeit_vcf_gz, whatshap_vcf_gz, allelic_count_file, output_tsv_file, chrom=None):
    
    # read the vcf files as tables
    shp = pd.read_csv(shapeit_vcf_gz, sep='\t', comment = '#' , 
header=None)
    whp = pd.read_csv(whatshap_vcf_gz, sep='\t', comment = '#' , header=None)
    
    tst = pd.read_csv(allelic_count_file, sep='\t', header=None)

    # rename the columns
    columns = 'Chromosome POS ID REF ALT Score FILTER INFO FORMAT Sample'.split()
    
    whp = whp.rename(columns={i: x for i, x in enumerate(columns)})
    shp = shp.rename(columns={i: x for i, x in enumerate(columns)})

    shp = shp.rename(columns = {'Sample':'GT'})
    shp = shp.assign(Chromosome = shp.Chromosome.astype(str)) 

    whp = whp.assign(Chromosome=whp.Chromosome.astype(str))
    whp = whp.assign(PS=[x.split(':')[-1] for x in whp.Sample])
    whp = whp.assign(whatshpGT=[x.split(':')[0] for x in whp.Sample])

    #merge them
    mgd = shp.loc[:,'Chromosome POS GT'.split()].merge(whp.loc[:,'Chromosome POS PS whatshpGT'.split()],
                                                        on = 'Chromosome POS'.split())
    
    # find if shapeit wants to swap the alleles for whatshap
    mgd = mgd.assign(whatshapGT = [x if x!='0/1' else '0|1' for x in mgd.whatshpGT])
    mgd = mgd.assign(is_same = mgd.GT ==mgd.whatshapGT)
    tmp = mgd.groupby('Chromosome PS'.split()).agg({'is_same':'mean'}).is_same>0.5

    #process the counts file
    tst = tst.rename(columns={i: x for i, x in enumerate('cell Chromosome PS allele bin_number counts'.split())})
    
    # some cell names are long, they need to trim and merge
    tst = tst.assign(cell = ['_'.join(x.split('_')[:2]) for x in tst.cell])
    tst = tst.groupby('cell Chromosome PS bin_number allele'.split()).agg({'counts':'sum'}).reset_index()

    # merging with shapeit and whatshap
    tst = tst.assign(PS=tst.PS.astype(str))
    tst = tst.assign(Chromosome = tst.Chromosome.astype(str))
    tstt = tst.merge(tmp.reset_index().loc[:,'Chromosome PS is_same'.split()], on = 'Chromosome PS'.split())
    tstt = tstt.assign(shapeit_allele =  (2-tstt.allele) * tstt.is_same + (tstt.allele-1) *(1-tstt.is_same))
    tstt = tstt.pivot(index='cell Chromosome PS bin_number'.split(), columns='shapeit_allele', values='counts').fillna(0).reset_index()
    tstt.to_csv(output_tsv_file,sep='\t', index=False)
    if chrom:
        rr = tstt.groupby('bin_number').agg({0:'sum',1:'sum'})
        rr = rr.assign(AF = rr[0]/(rr[1]+rr[0]))
        px.scatter(rr,x='bin_number',y='AF').write_html(f'{chrom}_DLP_tst.html')